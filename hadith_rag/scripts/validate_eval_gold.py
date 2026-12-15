"""Resolve v2 evaluation gold using the normalized-only SQLite database."""

import argparse
import collections
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.eval_gold import prepare_eval_records, resolve_gold_ids


def _read_records(database: Path) -> list[dict[str, Any]]:
    connection = sqlite3.connect(str(database))
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(hadith)")
        }
        required = {"id", "book", "arabic_norm", "chapter_title_norm"}
        missing = required - columns
        if missing:
            raise RuntimeError(
                "The SQLite database is missing normalized evaluation fields: "
                + ", ".join(sorted(missing))
            )
        return prepare_eval_records(
            [
                dict(row)
                for row in connection.execute(
                    "SELECT id, book, arabic_norm, chapter_title_norm "
                    "FROM hadith ORDER BY id"
                )
            ]
        )
    finally:
        connection.close()


def _resolve(gold: dict[str, Any], records: list[dict[str, Any]]) -> None:
    if gold.get("type") == "chapter":
        book_gold = dict(gold, scope="book_and_title")
        any_book_gold = dict(gold, scope="title_any_book", book=None)
        gold["expected_ids_book"] = resolve_gold_ids(book_gold, records)
        gold["expected_ids_any_book"] = resolve_gold_ids(any_book_gold, records)
        if gold.get("scope") == "title_any_book":
            gold["expected_ids"] = gold["expected_ids_any_book"]
        else:
            gold["expected_ids"] = gold["expected_ids_book"]
    else:
        gold["expected_ids"] = resolve_gold_ids(gold, records)
    gold["n_ids"] = len(gold["expected_ids"])
    gold["broken"] = gold["n_ids"] == 0
    gold["ambiguous"] = gold.get("type") == "anchor" and gold["n_ids"] > 15


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "hadith.db")
    parser.add_argument(
        "--input", type=Path, default=PROJECT_ROOT / "data" / "eval_queries.jsonl"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval_queries_resolved.jsonl",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "eval_gold_validation.md",
    )
    args = parser.parse_args()
    if not args.db.is_file():
        raise FileNotFoundError(f"SQLite database not found: {args.db}")
    if not args.input.is_file():
        raise FileNotFoundError(f"Evaluation set not found: {args.input}")

    records = _read_records(args.db)
    samples = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    broken: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    ambiguous_groups: dict[tuple[tuple[str, ...], str | None], list[dict[str, Any]]] = (
        collections.defaultdict(list)
    )
    gold_count = 0
    for sample in samples:
        gold = sample.get("gold")
        if gold is None:
            continue
        if not isinstance(gold, dict):
            raise ValueError(f"{sample.get('id', 'unknown')}: gold must be an object")
        _resolve(gold, records)
        gold_count += 1
        if gold["broken"]:
            broken.append(sample)
        if gold["ambiguous"]:
            ambiguous.append(sample)
            key = (tuple(gold["anchor_any"]), gold.get("book"))
            ambiguous_groups[key].append(sample)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples),
        encoding="utf-8",
    )
    broken_by_category = collections.Counter(
        row["category"] for row in broken
    )
    report = [
        "# Evaluation gold validation",
        "",
        f"- SQLite records checked: {len(records)}",
        f"- Evaluation rows: {len(samples)}",
        f"- Rows with retrieval gold: {gold_count}",
        f"- Broken gold (no matching normalized records): {len(broken)}",
        f"- Distinct broad anchors (>15 matching records): {len(ambiguous_groups)} "
        f"({len(ambiguous)} query rows)",
        "",
        "Gold matching uses `normalize_ar` on anchor/title fields and the "
        "normalized SQLite columns. It does not fold Arabic letter variants. "
        "Broken rows are retained in the resolved file but excluded by the "
        "retrieval evaluator. Raw user queries are not changed.",
        "",
        "## Broken rows by category",
    ]
    report.extend(
        f"- {category}: {count}"
        for category, count in sorted(broken_by_category.items())
    )
    if not broken_by_category:
        report.append("- None")
    report.extend(["", "## Broken gold details"])
    if broken:
        for row in broken:
            gold = row["gold"]
            details = gold.get("anchor_any") or gold.get("chapter_title")
            report.append(
                f"- {row['id']} [{row['category']}] book={gold.get('book')}: {details}"
            )
    else:
        report.append("- None")
    report.extend(["", "## Broad anchor gold"])
    if ambiguous_groups:
        for (anchors, book), group in sorted(ambiguous_groups.items()):
            gold = group[0]["gold"]
            report.append(
                f"- {list(anchors)} book={book} -> {gold['n_ids']} records "
                f"({len(group)} query rows)"
            )
    else:
        report.append("- None")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(
        f"Resolved {gold_count} gold rows; {len(broken)} broken, "
        f"{len(ambiguous)} broad. Wrote {args.output} and {args.report}"
    )


if __name__ == "__main__":
    main()
