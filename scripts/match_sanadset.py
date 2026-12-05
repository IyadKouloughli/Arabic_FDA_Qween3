"""Match arbml/Sanadset (separated <SANAD> and <MATN>) with train.json (Book, Grade, Chapter) by book + normalized text."""

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from _common import configure_utf8_stdio, resolve_path
from fda_qwen import factorize
from prepare_stage3_hadith_qa import (
    BOOK_AR,
    BOOK_QUESTIONS,
    CHAPTER_QUESTIONS,
    GRADE_AR,
    GRADE_QUESTIONS,
    SANAD_QUESTIONS,
    _clean_text,
    _format_prompt,
)

# Map plain normalized Arabic book keywords in Sanadset -> canonical BOOK_AR values
SANADSET_BOOK_ALIASES: Dict[str, List[str]] = {
    "صَحِيحُ الْبُخَارِيِّ": ["صحيح البخاري"],
    "صَحِيحُ مُسْلِمٍ": ["صحيح مسلم"],
    "سُنَنُ أَبِي دَاوُدَ": ["سنن أبي داود", "سنن ابي داود"],
    "جَامِعُ التِّرْمِذِيِّ": ["سنن الترمذي", "جامع الترمذي"],
    "سُنَنُ النَّسَائِيِّ": ["سنن النسائي"],
    "سُنَنُ ابْنِ مَاجَهْ": ["سنن ابن ماجه", "سنن ابن ماجة"],
}


def _norm_ar(s: str) -> str:
    """Normalize Arabic text for robust cross-corpus matching (no diacritics, no punct, unified alef/taa/yaa)."""
    s = factorize(s)[0]
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\u0621-\u064A\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _canonical_book_from_sanadset(book_str: str) -> Optional[str]:
    b_norm = _norm_ar(book_str)
    for canon, aliases in SANADSET_BOOK_ALIASES.items():
        for alias in aliases:
            if _norm_ar(alias) in b_norm:
                return canon
    return None


def _strip_tags(s: str) -> str:
    s = re.sub(r"</?[A-Za-z_]+[^>]*>", " ", s)
    s = _clean_text(s)
    return re.sub(r"^[،,\.:؛\-\s]+", "", s).strip()


def _extract_sanad_matn_from_hadith_field(hadith_xml: str) -> Optional[Tuple[str, str]]:
    m_s = re.search(r"<SANAD>(.*?)</SANAD>", hadith_xml, flags=re.DOTALL)
    m_m = re.search(r"<MATN>(.*?)</MATN>", hadith_xml, flags=re.DOTALL)
    if not m_s or not m_m:
        return None
    sanad = _strip_tags(m_s.group(1))
    matn = _strip_tags(m_m.group(1))
    if len(sanad) < 10 or len(matn.split()) < 4:
        return None
    return sanad, matn


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Match arbml/Sanadset with train.json by book + normalized text.")
    parser.add_argument(
        "--train_json",
        default=r"d:\iyad_kouloughli\iyad cours + projects\Ahadith paper\Arabic Morphology-Aware LLM\FDA + Base\hadith_data_tokenizers\hadith_data\train.json",
    )
    parser.add_argument("--out_dir", default="data/stage3_hadith_matched")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--plain_input_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install datasets first: pip install -q datasets") from exc

    print("Loading arbml/Sanadset from Hugging Face...")
    ds = load_dataset("arbml/Sanadset", split="train")

    # Index Sanadset by (canonical_book, first_8_words_of_norm_matn) -> list of (norm_matn, sanad, matn)
    idx_map: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = defaultdict(list)
    kept_sanadset = 0
    for row in ds:
        if str(row.get("Sanad_Length", "0")) == "0":
            continue
        canon_book = _canonical_book_from_sanadset(row.get("Book") or "")
        if not canon_book:
            continue
        extracted = _extract_sanad_matn_from_hadith_field(row.get("Hadith") or "")
        if not extracted:
            continue
        sanad, matn = extracted
        norm_m = _norm_ar(matn)
        words = norm_m.split()
        if len(words) < 5:
            continue
        key = (canon_book, " ".join(words[:6]))
        idx_map[key].append((norm_m, sanad, matn))
        kept_sanadset += 1
    print(f"Indexed {kept_sanadset} Sanadset records across the 6 canonical books.")

    with open(args.train_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    matched_rows = []
    book_stats = Counter()
    for r_idx, rec in enumerate(records):
        book_ar = BOOK_AR.get((rec.get("Book") or "").strip(), "")
        if not book_ar:
            continue
        raw = _clean_text(rec.get("Arabic_Text") or "")
        if not raw or re.search(r"[A-Za-z]", raw):
            continue
        norm_raw = _norm_ar(raw)

        # Find best matching Sanadset matn that appears inside norm_raw
        best_pair: Optional[Tuple[str, str]] = None
        raw_words = norm_raw.split()
        for start in range(max(0, len(raw_words) - 5)):
            key = (book_ar, " ".join(raw_words[start : start + 6]))
            if key not in idx_map:
                continue
            for norm_m, s_txt, m_txt in idx_map[key]:
                if norm_m in norm_raw:
                    best_pair = (s_txt, m_txt)
                    break
            if best_pair is not None:
                break

        if best_pair is not None:
            book_stats[book_ar] += 1
            matched_rows.append(
                {
                    "record_idx": r_idx,
                    "book_ar": book_ar,
                    "chapter_ar": _clean_text(rec.get("Chapter_Title_Arabic") or ""),
                    "grade_ar": GRADE_AR.get((rec.get("Grade") or "").strip(), ""),
                    "arabic_text": raw,
                    "sanad": best_pair[0],
                    "matn": best_pair[1],
                }
            )

    print(f"Matched {len(matched_rows)} / {len(records)} train.json records!")
    print("Per-book matches:", dict(book_stats))

    rng = random.Random(args.seed)
    indices = list(range(len(matched_rows)))
    rng.shuffle(indices)
    val_set = set(indices[: int(len(indices) * args.val_ratio)])

    train_items, val_items = [], []
    task_stats = Counter()
    for idx, m in enumerate(matched_rows):
        target = val_items if idx in val_set else train_items

        def _pick_in() -> str:
            return m["matn"] if rng.random() < 0.5 else m["arabic_text"]

        def _add(task: str, q: str, h_in: str, ans: str) -> None:
            plain = rng.random() < args.plain_input_ratio
            target.append(
                {
                    "task": task,
                    "prompt": _format_prompt(q, h_in, plain),
                    "answer": f" {ans}",
                    "book": m["book_ar"],
                }
            )
            task_stats[task] += 1

        if m["grade_ar"]:
            _add("grade", rng.choice(GRADE_QUESTIONS), _pick_in(), m["grade_ar"])
        if m["book_ar"]:
            _add("book", rng.choice(BOOK_QUESTIONS), _pick_in(), m["book_ar"])
        if m["chapter_ar"]:
            _add("chapter", rng.choice(CHAPTER_QUESTIONS), _pick_in(), m["chapter_ar"])
        _add("sanad", rng.choice(SANAD_QUESTIONS), m["matn"], m["sanad"])

    out_dir = resolve_path(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    for fname, items in [("train_qa.jsonl", train_items), ("val_qa.jsonl", val_items)]:
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Saved {len(train_items)} train + {len(val_items)} val Q&A -> {out_dir}")
    print("Task counts:", dict(task_stats))


if __name__ == "__main__":
    main()

