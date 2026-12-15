"""Evaluate v2 router labels while passing each raw query to the router."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.llm_client import OpenAICompatibleClient
from hadith_rag.normalize import normalize_ar
from hadith_rag.router import Router
from hadith_rag.settings import load_settings


def _books() -> list[str]:
    path = PROJECT_ROOT / "config" / "book_aliases.json"
    return json.loads(path.read_text(encoding="utf-8"))["canonical_books"]


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass


def _confidence_band(confidence: float) -> str:
    if confidence < 0.5:
        return "<0.50"
    if confidence < 0.75:
        return "0.50-0.74"
    return ">=0.75"


def _matches_text(actual: str | None, accepted: list[str]) -> bool:
    normalized = {normalize_ar(item) for item in accepted if item}
    actual_normalized = normalize_ar(actual or "")
    return actual_normalized in normalized if normalized else not actual_normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval_queries.jsonl",
        help="JSONL with query and expected labels",
    )
    parser.add_argument("--limit", type=int, default=100, help="0 means all rows")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    _load_env()
    settings = load_settings()
    client = OpenAICompatibleClient(
        model=os.getenv("LLM_MODEL", settings["router"]["model"]),
        base_url=os.getenv("LLM_BASE_URL"),
        api_key=os.getenv("LLM_API_KEY"),
    )
    router = Router(
        client,
        _books(),
        confidence_min=float(settings["router"]["confidence_min"]),
        confidence_retrieve=float(settings["router"]["confidence_retrieve"]),
    )
    checks = defaultdict(lambda: {"correct": 0, "total": 0})
    confidence_bands = defaultdict(lambda: {"correct": 0, "total": 0})
    clarity_bands = defaultdict(lambda: {"correct": 0, "total": 0})
    evaluated = 0
    with args.input.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if args.limit and evaluated >= args.limit:
                break
            if not line.strip():
                continue
            sample = json.loads(line)
            if "checks" in sample and "router" not in sample["checks"]:
                continue
            if "expected" not in sample:
                raise ValueError(
                    f"Line {line_number} needs an 'expected' object with labels"
                )
            routed = router.route(sample["query"])
            expected = sample["expected"]
            evaluated += 1
            actual_action = (
                "clarify" if router.gate(routed) == "ask" else "retrieve"
            )

            expected_intents = expected.get("intents")
            if expected_intents is not None:
                checks["intents"]["correct"] += int(
                    set(routed.intents) == set(expected_intents)
                )
                checks["intents"]["total"] += 1

            filters = expected.get("filters")
            if not isinstance(filters, dict):
                filters = {
                    key: expected[key]
                    for key in ("book", "chapter", "grade")
                    if key in expected
                }
            for key in ("book", "grade"):
                if key in filters:
                    checks[f"filter.{key}"]["correct"] += int(
                        getattr(routed.filters, key) == filters[key]
                    )
                    checks[f"filter.{key}"]["total"] += 1
            if "chapter" in filters:
                chapter_accept = expected.get("chapter_accept")
                accepted = chapter_accept or [filters["chapter"]]
                matched = (
                    _matches_text(routed.filters.chapter, accepted)
                    if filters["chapter"] is not None
                    else routed.filters.chapter is None
                )
                checks["filter.chapter"]["correct"] += int(matched)
                checks["filter.chapter"]["total"] += 1

            if "hadith_text" in expected:
                accepted_text = expected.get("hadith_text_accept")
                if accepted_text is None:
                    accepted_text = (
                        [expected["hadith_text"]]
                        if expected["hadith_text"] is not None
                        else []
                    )
                checks["hadith_text"]["correct"] += int(
                    _matches_text(routed.hadith_text, accepted_text)
                )
                checks["hadith_text"]["total"] += 1

            if expected.get("limit") is not None:
                checks["limit"]["correct"] += int(
                    routed.limit == int(expected["limit"])
                )
                checks["limit"]["total"] += 1

            if expected.get("action") is not None:
                checks["action"]["correct"] += int(
                    actual_action == expected["action"]
                )
                checks["action"]["total"] += 1

            actual_band = _confidence_band(routed.confidence)
            confidence_correct = (
                expected_intents is None
                or set(routed.intents) == set(expected_intents)
            )
            if expected.get("action") is not None:
                confidence_correct = (
                    confidence_correct and actual_action == expected["action"]
                )
            confidence_bands[actual_band]["correct"] += int(confidence_correct)
            confidence_bands[actual_band]["total"] += 1
            expected_clarity = sample.get("clarity")
            if expected_clarity:
                expected_band = {
                    "unclear": "<0.50",
                    "medium": "0.50-0.74",
                    "clear": ">=0.75",
                }.get(expected_clarity)
                if expected_band is None:
                    raise ValueError(
                        f"Line {line_number} has unknown clarity label: {expected_clarity}"
                    )
                clarity_bands[expected_clarity]["correct"] += int(
                    actual_band == expected_band
                )
                clarity_bands[expected_clarity]["total"] += 1

    if evaluated == 0:
        raise ValueError("No router-check rows were found in the evaluation file")
    print(f"Router rows evaluated: {evaluated}")
    print("Check          | Correct / total | Accuracy")
    for name in sorted(checks):
        total = checks[name]["total"]
        correct = checks[name]["correct"]
        print(f"{name:14} | {correct:>3} / {total:<3}      | {correct / total:.1%}")

    print("\nExpected clarity | Correct / total | Confidence-band accuracy")
    for clarity in ("unclear", "medium", "clear"):
        total = clarity_bands[clarity]["total"]
        correct = clarity_bands[clarity]["correct"]
        if total:
            print(f"{clarity:16} | {correct:>3} / {total:<3}      | {correct / total:.1%}")

    print("\nActual confidence | Correct / total | Intent/action accuracy")
    for band in ("<0.50", "0.50-0.74", ">=0.75"):
        total = confidence_bands[band]["total"]
        correct = confidence_bands[band]["correct"]
        if total:
            print(f"{band:16} | {correct:>3} / {total:<3}      | {correct / total:.1%}")


if __name__ == "__main__":
    main()
