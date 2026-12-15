"""Create a seeded, record-linked evaluation set without fabricating Hadith text."""

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hadith_rag.normalize import normalize_ar

ARABIC_BOOK_NAMES = {
    "Jami` at-Tirmidhi": "جامع الترمذي",
    "Sahih Muslim": "صحيح مسلم",
    "Sahih al-Bukhari": "صحيح البخاري",
    "Sunan Abi Dawud": "سنن أبي داود",
    "Sunan Ibn Majah": "سنن ابن ماجه",
    "Sunan an-Nasa'i": "سنن النسائي",
}


def build(input_path: Path, output_path: Path, count: int, seed: int) -> int:
    with input_path.open("r", encoding="utf-8") as file:
        rows = json.load(file)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected non-empty JSON list in {input_path}")
    rng = random.Random(seed)
    selected = rng.sample(list(enumerate(rows, start=1)), min(count, len(rows)))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        written = 0
        for sample_index, (record_id, row) in enumerate(selected):
            normalized = normalize_ar(row.get("Arabic_Text") or "")
            words = normalized.split()
            if len(words) < 6:
                continue
            quote = " ".join(words[: min(12, max(6, len(words) // 3))])
            query_type = (
                "partial_quote",
                "paraphrase_prompt",
                "wrong_wording_partial",
                "book_filtered",
                "chapter_list",
            )[sample_index % 5]
            if query_type == "paraphrase_prompt":
                query = f"ما الحديث الذي يتحدث عن: {quote}"
                intents = ["find_hadith"]
            elif query_type == "wrong_wording_partial":
                # Drop an interior word to model an incomplete/mistyped quote
                # without inventing a replacement Hadith wording.
                quote_words = quote.split()
                if len(quote_words) > 3:
                    quote_words.pop(len(quote_words) // 2)
                query = " ".join(quote_words)
                quote = query
                intents = ["find_hadith"]
            elif query_type == "book_filtered":
                arabic_book = ARABIC_BOOK_NAMES.get(row.get("Book"), "الكتاب")
                query = f"في {arabic_book}: {quote}"
                intents = ["find_hadith"]
            elif query_type == "chapter_list":
                query = f"أعطني 3 أحاديث من {row.get('Chapter_Title_Arabic') or ''}"
                intents = ["list_by_chapter"]
            else:
                query = quote
                intents = ["find_hadith"]
            record = {
                "query": query,
                "hadith_text": quote if query_type != "chapter_list" else None,
                "expected_id": record_id,
                "expected_ids": [],
                "type": query_type,
                "intents": intents,
                "filters": {
                    "book": row.get("Book") if query_type in {"book_filtered", "chapter_list"} else None,
                    "chapter": row.get("Chapter_Title_Arabic") if query_type == "chapter_list" else None,
                },
            }
            record["expected"] = {
                "intents": intents,
                **(
                    {"book": row.get("Book")}
                    if query_type in {"book_filtered", "chapter_list"}
                    else {}
                ),
                **(
                    {"chapter": row.get("Chapter_Title_Arabic")}
                    if query_type == "chapter_list"
                    else {}
                ),
            }
            if query_type == "chapter_list":
                record["expected_ids"] = [
                    i
                    for i, candidate in enumerate(rows, start=1)
                    if candidate.get("Book") == row.get("Book")
                    and candidate.get("Chapter_Number") == row.get("Chapter_Number")
                ]
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "meeAtif_data" / "train.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "eval_queries_v1.jsonl")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    count = build(args.input, args.output, args.count, args.seed)
    print(f"Wrote {count} evaluation queries to {args.output}")
    print("Paraphrase prompts use source wording and require human review; no Hadith text was generated.")


if __name__ == "__main__":
    main()
