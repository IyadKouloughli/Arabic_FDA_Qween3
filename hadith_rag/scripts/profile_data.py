"""Inspect the downloaded Hadith JSON and write reports/data_profile.md."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.data import grade_category


def _display(value: Any) -> str:
    if value is None:
        return "(null)"
    if value == "":
        return "(empty string)"
    return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def build_report(input_path: Path, output_path: Path, seed: int = 42) -> None:
    with input_path.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"Expected a JSON array of records in {input_path}")

    columns = list(dict.fromkeys(key for row in records for key in row))
    null_counts = {
        column: sum(row.get(column) is None for row in records)
        for column in columns
    }
    book_counts = Counter(row.get("Book", "") for row in records)
    grade_counts = Counter(row.get("Grade", "") for row in records)
    category_counts = Counter(grade_category(row.get("Grade")) for row in records)

    lines = [
        "# Hadith dataset profile",
        "",
        f"- **Input:** `{input_path.as_posix()}`",
        f"- **Rows:** {len(records):,}",
        f"- **Columns:** {len(columns)}",
        "- **Sampling:** up to two records per book, deterministic seed 42; Arabic text shown as a 300-character excerpt.",
        "- **Language policy:** English columns are profiled but excluded from the RAG corpus/index.",
        "",
        "## Columns and null counts",
        "",
        "| Column | Null / missing rows |",
        "|---|---:|",
    ]
    lines.extend(f"| `{column}` | {null_counts[column]:,} |" for column in columns)
    lines.extend(["", "## Records per book", "", "| Dataset Book value | Records |", "|---|---:|"])
    lines.extend(f"| {_display(book)} | {count:,} |" for book, count in sorted(book_counts.items()))

    lines.extend(["", "## Grade categories", "", "| Category | Records |", "|---|---:|"])
    lines.extend(f"| {category} | {count:,} |" for category, count in sorted(category_counts.items()))
    lines.extend(["", "## Distinct grade values", "", "| Grade value (verbatim) | Records |", "|---|---:|"])
    lines.extend(
        f"| {_display(grade)} | {count:,} |"
        for grade, count in sorted(grade_counts.items(), key=lambda item: (str(item[0]).casefold(), str(item[0])))
    )

    rng = random.Random(seed)
    lines.extend(["", "## Sample records by book", ""])
    for book in sorted(book_counts, key=lambda value: str(value).casefold()):
        rows = [row for row in records if row.get("Book") == book]
        lines.extend([f"### {_display(book)}", ""])
        for sample_no, row in enumerate(rng.sample(rows, min(2, len(rows))), start=1):
            arabic = " ".join(str(row.get("Arabic_Text") or "").split())
            excerpt = arabic[:300] + ("…" if len(arabic) > 300 else "")
            lines.extend(
                [
                    f"{sample_no}. Chapter `{_display(row.get('Chapter_Number'))}` — "
                    f"{_display(row.get('Chapter_Title_Arabic'))}; "
                    f"grade: `{_display(row.get('Grade'))}`; "
                    f"in-book reference: `{_display(row.get('In-book reference'))}`.",
                    "",
                    f"   > {excerpt}",
                    "",
                ]
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "meeAtif_data" / "train.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "data_profile.md",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_report(args.input, args.output, args.seed)
    print(f"Wrote dataset profile to {args.output}")


if __name__ == "__main__":
    main()
