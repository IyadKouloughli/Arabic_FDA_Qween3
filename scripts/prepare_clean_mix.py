"""Build a clean, deduplicated, strictly Arabic ~5M training dataset for Qwen3 FDA.

Strict 7-step Arabic preprocessing pipeline:
  1. Strip invisible Unicode control/format chars (Cf + zero-width / BOM)
  2. Remove digits of ANY language (all Unicode category N* numerals)
  3. Space out punctuation ([.,;:!?'"()[]{}«»؟؛،])
  4. Remove tatweel (U+0640)
  5. Remove internal newlines (\n, \r)
  6. Remove any non-Arabic language/symbols (strip Chinese, Cyrillic, Latin, math/wiki symbols)
  7. Whitespace cleanup

Also handles clean Hadith lines (`>= 65%` marked) by vocalizing fixed multi-word eulogies
(`صلى الله عليه وسلم`, `رضي/رضى الله عنه/عنها/عنهما/عنهم`) before verifying zero bare >= 3-letter words,
and enforces 0 overlap against `unified_eval_datasets/*` and `val_diac.txt`.
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
import unicodedata
from typing import Dict, Iterable, List, Optional, Set, Tuple

from _common import WORKSPACE_ROOT, configure_utf8_stdio, resolve_path
from fda_qwen.constants import CHAR2ID, OTHER, TATWEEL, is_mark
from fda_qwen.factorize import factorize

_PUNCT_CHARS = set(".,;:!?'\"()[]{}«»؟؛،")
_PUNCT_SPACING_RE = re.compile(r"([.,;:!\?\'\x22()\[\]{}«»؟؛،])")
_DISALLOWED_CHAR_RE = re.compile(
    r"[^\u0610-\u061A\u0621-\u063F\u0641-\u065F\u0670\u0671"
    r"\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED"
    r" .,;:!\?\'\x22()\[\]{}«»؟؛،]"
)
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*\)|\[\s*\]|«\s*»")
_MULTI_SPACE_RE = re.compile(r" +")

_EULOGY_MAP = {
    "صلى الله عليه وسلم": "صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ",
    "رضي الله عنه": "رَضِيَ اللَّهُ عَنْهُ",
    "رضى الله عنه": "رَضِيَ اللَّهُ عَنْهُ",
    "رضي الله عنها": "رَضِيَ اللَّهُ عَنْهَا",
    "رضى الله عنها": "رَضِيَ اللَّهُ عَنْهَا",
    "رضي الله عنهما": "رَضِيَ اللَّهُ عَنْهُمَا",
    "رضى الله عنهما": "رَضِيَ اللَّهُ عَنْهُمَا",
    "رضي الله عنهم": "رَضِيَ اللَّهُ عَنْهُمْ",
    "رضى الله عنهم": "رَضِيَ اللَّهُ عَنْهُمْ",
}
_EULOGY_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(_EULOGY_MAP, key=len, reverse=True)) + r")(?!\w)"
)


def _keep_strict_arabic_char(ch: str) -> bool:
    if ch == TATWEEL:
        return False
    cat = unicodedata.category(ch)
    if cat == "Cf" or cat.startswith("N"):
        return False
    if ch == " " or ch in _PUNCT_CHARS:
        return True
    return (ch in CHAR2ID) or is_mark(ch)


def preprocess_strict_arabic(text: str) -> str:
    """Apply strict 7-step Arabic-only cleaning (zero digits, zero foreign scripts)."""
    text = text.replace("\n", " ").replace("\r", " ")
    text = _PUNCT_SPACING_RE.sub(r" \1 ", text)
    cleaned = _DISALLOWED_CHAR_RE.sub("", text)
    cleaned = _EMPTY_BRACKETS_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def vocalize_eulogies(text: str) -> str:
    """Restore standard vocalization on fixed bare Hadith eulogy formulas."""
    return _EULOGY_RE.sub(lambda m: _EULOGY_MAP[m.group(1)], text)


def analyze_line(text: str) -> Tuple[str, int, float, float, int]:
    """Return (surface, arabic_word_count, mark_ratio, other_ratio, bare_3plus_words)."""
    surf, cls = factorize(text)
    ar_letters = marked = other = 0
    ar_words = bare_bad = 0
    cur_l = cur_m = 0
    for ch, c in zip(surf + " ", cls + [0]):
        if c == OTHER:
            other += 1
        if ch.isspace():
            if cur_l > 0:
                ar_words += 1
                if cur_l >= 3 and cur_m == 0:
                    bare_bad += 1
            cur_l = cur_m = 0
        elif CHAR2ID.get(ch, 1) >= 2:
            cur_l += 1
            ar_letters += 1
            if c != OTHER and c > 0:
                marked += 1
                cur_m += 1
    mark_ratio = marked / max(ar_letters, 1)
    other_ratio = other / max(ar_letters, 1)
    return surf, ar_words, mark_ratio, other_ratio, bare_bad


def load_eval_surfaces(eval_dir: str) -> Set[str]:
    surfaces: Set[str] = set()
    for fname in os.listdir(eval_dir):
        if fname.endswith("_gold.txt") or fname.endswith("_raw.txt"):
            with open(os.path.join(eval_dir, fname), "r", encoding="utf-8", errors="replace") as f:
                for ln in f:
                    s = ln.strip()
                    if s:
                        surfaces.add(factorize(s)[0])
                        surfaces.add(factorize(preprocess_strict_arabic(s))[0])
                        surfaces.add(factorize(preprocess_strict_arabic(vocalize_eulogies(s)))[0])
    return surfaces


def _iter_open_hadith_col1(open_hadith_dir: str) -> Iterable[str]:
    """Yield raw Hadith text (column 1) from all `*mushakkala*.csv` files."""
    for fp in sorted(glob.glob(os.path.join(open_hadith_dir, "*", "*mushakkala*.csv"))):
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[1].strip():
                    yield row[1]


def _iter_file_lines(src_path: str) -> Iterable[str]:
    with open(src_path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            yield ln


def sample_clean_diac(
    src_path: Optional[str],
    word_budget: int,
    banned_surfaces: Set[str],
    min_words: int = 4,
    min_mark_ratio: float = 0.65,
    max_other_ratio: float = 0.0,
    require_zero_bare_words: bool = True,
    apply_eulogy_fix: bool = False,
    max_scan: Optional[int] = None,
    seed: int = 42,
    lines_iter: Optional[Iterable[str]] = None,
) -> Tuple[List[str], int, int]:
    """Stream `src_path` (or `lines_iter`), clean + filter lines, and sample up to `word_budget` words."""
    candidates: List[Tuple[str, str, str, int]] = []
    scanned = 0
    stream = lines_iter if lines_iter is not None else _iter_file_lines(src_path or "")
    for ln in stream:
        scanned += 1
        if max_scan and scanned > max_scan:
            break
        raw = ln.strip()
        if not raw:
            continue
        cleaned_raw = preprocess_strict_arabic(raw)
        if not cleaned_raw:
            continue
        raw_surf = factorize(cleaned_raw)[0]
        if raw_surf in banned_surfaces:
            continue
        text = vocalize_eulogies(cleaned_raw) if apply_eulogy_fix else cleaned_raw
        surf, ar_words, mark_r, other_r, bare_bad = analyze_line(text)
        if ar_words < min_words or mark_r < min_mark_ratio:
            continue
        if max_other_ratio == 0.0 and other_r > 0.0:
            continue
        if max_other_ratio > 0.0 and other_r >= max_other_ratio:
            continue
        if require_zero_bare_words and bare_bad > 0:
            continue
        if surf in banned_surfaces:
            continue
        candidates.append((text, raw_surf, surf, ar_words))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    kept: List[str] = []
    total_words = 0
    for text, raw_surf, surf, nw in candidates:
        if raw_surf in banned_surfaces or surf in banned_surfaces:
            continue
        if word_budget > 0 and total_words >= word_budget:
            break
        banned_surfaces.add(raw_surf)
        banned_surfaces.add(surf)
        kept.append(text)
        total_words += nw
    return kept, scanned, total_words


def sample_clean_plain(
    src_path: str,
    word_budget: int,
    banned_surfaces: Set[str],
    min_words: int = 4,
    seed: int = 42,
) -> Tuple[List[str], int]:
    """Create 0%-diacritic strictly Arabic plain lines disjoint from `banned_surfaces`."""
    candidates: List[Tuple[str, int]] = []
    with open(src_path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            raw = ln.strip()
            if not raw:
                continue
            cleaned = preprocess_strict_arabic(raw)
            if not cleaned:
                continue
            surf, _ = factorize(cleaned)
            ar_words = sum(1 for w in surf.split() if any(CHAR2ID.get(c, 1) >= 2 for c in w))
            if ar_words < min_words or surf in banned_surfaces:
                continue
            candidates.append((surf, ar_words))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    kept: List[str] = []
    total_words = 0
    for surf, nw in candidates:
        if surf in banned_surfaces:
            continue
        if word_budget > 0 and total_words >= word_budget:
            break
        banned_surfaces.add(surf)
        kept.append(surf)
        total_words += nw
    return kept, total_words


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Build strict-Arabic deduplicated ~5M training mix.")
    parser.add_argument("--out_dir", default="data")
    parser.add_argument("--hadith_source", choices=["legacy", "open_hadith"], default="open_hadith")
    parser.add_argument("--hadith_words", type=int, default=0, help="0 = keep all clean Hadith lines.")
    parser.add_argument("--tashkeela_words", type=int, default=2_200_000)
    parser.add_argument("--msa_words", type=int, default=1_000_000)
    parser.add_argument("--plain_words", type=int, default=2_500_000)
    parser.add_argument("--val_lines_per_src", type=int, default=350)
    parser.add_argument("--min_mark_ratio", type=float, default=0.65)
    parser.add_argument("--min_words", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = resolve_path(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    eval_src = os.path.join(WORKSPACE_ROOT, "unified_eval_datasets")
    eval_dst = os.path.join(out_dir, "eval_datasets")
    os.makedirs(eval_dst, exist_ok=True)
    for fn in os.listdir(eval_src):
        if fn.endswith(".txt"):
            shutil.copy2(os.path.join(eval_src, fn), os.path.join(eval_dst, fn))

    banned = load_eval_surfaces(eval_src)
    print(f"[Prep] Loaded {len(banned):,} held-out eval surfaces to exclude.")

    hadith_train = os.path.join(WORKSPACE_ROOT, "hadith_data_tokenizers", "preprocessed", "train.txt")
    tash_train = os.path.join(WORKSPACE_ROOT, "tashkeel_data", "preprocessed", "train.txt")
    msa_train = os.path.join(WORKSPACE_ROOT, "MSA", "preprocessed", "train.txt")
    msa_plain = os.path.join(WORKSPACE_ROOT, "MSA", "preprocessed", "train_surface.txt")

    hadith_val = os.path.join(WORKSPACE_ROOT, "hadith_data_tokenizers", "preprocessed", "val.txt")
    tash_val = os.path.join(WORKSPACE_ROOT, "tashkeel_data", "preprocessed", "val.txt")
    msa_val = os.path.join(WORKSPACE_ROOT, "MSA", "preprocessed", "val.txt")

    val_lines: List[str] = []
    val_stats: Dict[str, int] = {}
    for tag, vp, use_eul in [
        ("hadith_val", hadith_val, True),
        ("tashkeela_val", tash_val, False),
        ("msa_val", msa_val, False),
    ]:
        if os.path.isfile(vp):
            rows, _, _ = sample_clean_diac(
                vp,
                word_budget=10_000_000,
                banned_surfaces=banned,
                min_words=args.min_words,
                min_mark_ratio=args.min_mark_ratio,
                require_zero_bare_words=True,
                apply_eulogy_fix=use_eul,
                seed=args.seed,
            )
            chosen = rows[: args.val_lines_per_src]
            val_lines.extend(chosen)
            val_stats[tag] = len(chosen)

    rng = random.Random(args.seed)
    rng.shuffle(val_lines)
    val_path = os.path.join(out_dir, "val_diac.txt")
    with open(val_path, "w", encoding="utf-8") as vf:
        vf.write("\n".join(val_lines) + "\n")

    if args.hadith_source == "open_hadith":
        open_hadith_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "hadith_data",
            "Open-Hadith-Data-master",
        )
        h_rows, h_scan, h_words = sample_clean_diac(
            None,
            word_budget=args.hadith_words,
            banned_surfaces=banned,
            min_words=args.min_words,
            min_mark_ratio=args.min_mark_ratio,
            require_zero_bare_words=True,
            apply_eulogy_fix=True,
            seed=args.seed,
            lines_iter=_iter_open_hadith_col1(open_hadith_dir),
        )
    else:
        h_rows, h_scan, h_words = sample_clean_diac(
            hadith_train,
            word_budget=args.hadith_words,
            banned_surfaces=banned,
            min_words=args.min_words,
            min_mark_ratio=args.min_mark_ratio,
            require_zero_bare_words=True,
            apply_eulogy_fix=True,
            seed=args.seed,
        )
    t_rows, t_scan, t_words = sample_clean_diac(
        tash_train,
        word_budget=args.tashkeela_words,
        banned_surfaces=banned,
        min_words=args.min_words,
        min_mark_ratio=args.min_mark_ratio,
        require_zero_bare_words=True,
        apply_eulogy_fix=False,
        max_scan=500_000,  # Avoid full 1.06M line pass; 500k already yields >5.5M clean words
        seed=args.seed + 1,
    )
    m_rows, m_scan, m_words = sample_clean_diac(
        msa_train,
        word_budget=args.msa_words,
        banned_surfaces=banned,
        min_words=args.min_words,
        min_mark_ratio=args.min_mark_ratio,
        require_zero_bare_words=True,
        apply_eulogy_fix=False,
        seed=args.seed + 2,
    )

    train_diac = h_rows + t_rows + m_rows
    rng.shuffle(train_diac)
    diac_path = os.path.join(out_dir, "train_diac.txt")
    with open(diac_path, "w", encoding="utf-8") as df:
        df.write("\n".join(train_diac) + "\n")

    plain_rows, plain_words = sample_clean_plain(
        msa_plain,
        word_budget=args.plain_words,
        banned_surfaces=banned,
        min_words=args.min_words,
        seed=args.seed + 3,
    )
    plain_path = os.path.join(out_dir, "train_plain.txt")
    with open(plain_path, "w", encoding="utf-8") as pf:
        pf.write("\n".join(plain_rows) + "\n")

    summary = {
        "train_diac_file": diac_path,
        "train_diac_lines": len(train_diac),
        "train_diac_words": h_words + t_words + m_words,
        "sources": {
            "hadith_clean": {"lines": len(h_rows), "words": h_words, "scanned": h_scan},
            "tashkeela_clean": {"lines": len(t_rows), "words": t_words, "scanned": t_scan},
            "msa_clean": {"lines": len(m_rows), "words": m_words, "scanned": m_scan},
        },
        "train_plain_file": plain_path,
        "train_plain_lines": len(plain_rows),
        "train_plain_words": plain_words,
        "val_diac_file": val_path,
        "val_diac_lines": len(val_lines),
        "val_breakdown": val_stats,
        "eval_dir": eval_dst,
        "filter_rules": {
            "strict_arabic_only_no_foreign_scripts_no_digits": True,
            "hadith_fixed_eulogies_vocalized": True,
            "min_words": args.min_words,
            "min_mark_ratio": args.min_mark_ratio,
            "require_zero_bare_3plus_letter_words": True,
            "zero_overlap_with_eval_and_val": True,
        },
    }
    sum_path = os.path.join(out_dir, "dataset_summary.json")
    with open(sum_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
