"""Build verified Arabic Stage 3 SFT Q&A dataset from hadith_data/train.json."""

import argparse
import json
import os
import random
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from _common import configure_utf8_stdio, resolve_path
from fda_qwen import factorize


BOOK_AR: Dict[str, str] = {
    "Sahih Muslim": "صَحِيحُ مُسْلِمٍ",
    "Sahih al-Bukhari": "صَحِيحُ الْبُخَارِيِّ",
    "Sunan an-Nasa'i": "سُنَنُ النَّسَائِيِّ",
    "Sunan Abi Dawud": "سُنَنُ أَبِي دَاوُدَ",
    "Sunan Ibn Majah": "سُنَنُ ابْنِ مَاجَهْ",
    "Jami` at-Tirmidhi": "جَامِعُ التِّرْمِذِيِّ",
}

GRADE_AR: Dict[str, str] = {
    "Sahih (Darussalam)": "صَحِيحٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Sahih, Sahih (Darussalam)": "صَحِيحٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Sahih, (Darussalam)": "صَحِيحٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Sah, Sahih (Darussalam)": "صَحِيحٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Sahih (Al-Albani)": "صَحِيحٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Hasan (Darussalam)": "حَسَنٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Hasan, (Darussalam)": "حَسَنٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Hasan (Al-Albani)": "حَسَنٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Hasan Sahih (Al-Albani)": "حَسَنٌ صَحِيحٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if (Darussalam)": "ضَعِيفٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Da’if (Darussalam)": "ضَعِيفٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Da if (Darussalam)": "ضَعِيفٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Daif (Darussalam)": "ضَعِيفٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Da'if, (Darussalam)": "ضَعِيفٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Da,if (Darussalam)": "ضَعِيفٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Da'if (Al-Albani)": "ضَعِيفٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da`if (Weak) (Al-Albani)": "ضَعِيفٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if in chain (Al-Albani)": "ضَعِيفُ الإِسْنَادِ (حُكْمُ الأَلْبَانِيِّ)",
    "Sahih in chain (Al-Albani)": "صَحِيحُ الإِسْنَادِ (حُكْمُ الأَلْبَانِيِّ)",
    "Hasan in chain (Al-Albani)": "حَسَنُ الإِسْنَادِ (حُكْمُ الأَلْبَانِيِّ)",
    "Sahih li ghairih (Al-Albani)": "صَحِيحٌ لِغَيْرِهِ (حُكْمُ الأَلْبَانِيِّ)",
    "Hasan li ghairih (Al-Albani)": "حَسَنٌ لِغَيْرِهِ (حُكْمُ الأَلْبَانِيِّ)",
    "Sahih Maqtu' (Al-Albani)": "صَحِيحٌ مَقْطُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Hasan Maqtu' (Al-Albani)": "حَسَنٌ مَقْطُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if Maqtu' (Al-Albani)": "ضَعِيفٌ مَقْطُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Maqtu' (Al-Albani)": "مَقْطُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Sahih Mauquf (Al-Albani)": "صَحِيحٌ مَوْقُوفٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Hasan Mauquf (Al-Albani)": "حَسَنٌ مَوْقُوفٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if Mauquf (Al-Albani)": "ضَعِيفٌ مَوْقُوفٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Mauquf (Al-Albani)": "مَوْقُوفٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Sahih Marfu' (Al-Albani)": "صَحِيحٌ مَرْفُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if Marfu' (Al-Albani)": "ضَعِيفٌ مَرْفُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Sahih Mutawatir (Al-Albani)": "صَحِيحٌ مُتَوَاتِرٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Munkar (Al-Albani)": "مُنْكَرٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if Munkar (Al-Albani)": "ضَعِيفٌ مُنْكَرٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Shadh (Al-Albani)": "شَاذٌّ (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if Jiddan (Al-Albani)": "ضَعِيفٌ جِدًّا (حُكْمُ الأَلْبَانِيِّ)",
    "Da'if mursal (Al-Albani)": "ضَعِيفٌ مُرْسَلٌ (حُكْمُ الأَلْبَانِيِّ)",
    "Maudu’ (Darussalam)": "مَوْضُوعٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Maudu (fabricated) (Darussalam)": "مَوْضُوعٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Maudu' (Darussalam)": "مَوْضُوعٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Mawdu' (Darussalam)": "مَوْضُوعٌ (حُكْمُ دَارِ السَّلَامِ)",
    "Mawdu' (Fabricated) (Al-Albani)": "مَوْضُوعٌ (حُكْمُ الأَلْبَانِيِّ)",
}

GRADE_QUESTIONS = [
    "مَا دَرَجَةُ هَذَا الْحَدِيثِ؟",
    "مَا حُكْمُ هَذَا الْحَدِيثِ؟",
]
BOOK_QUESTIONS = [
    "فِي أَيِّ كِتَابٍ وَرَدَ هَذَا الْحَدِيثُ؟",
    "مَا مَصْدَرُ هَذَا الْحَدِيثِ؟",
]
CHAPTER_QUESTIONS = [
    "فِي أَيِّ بَابٍ وَرَدَ هَذَا الْحَدِيثُ؟",
    "مَا بَابُ هَذَا الْحَدِيثِ؟",
]
SANAD_QUESTIONS = [
    "مَا سَنَدُ هَذَا الْحَدِيثِ؟",
    "اذْكُرْ إِسْنَادَ هَذَا الْمَتْنِ:",
]


SANAD_START = ("حدثنا", "حدثني", "أخبرنا", "أخبرني", "وحدثنا", "وحدثني", "أنبأنا", "سمعت", "عن ")
NON_PURE_SANAD = ("قال أبو عيسى", "؟", "!", "كان رجل", "كنت ", "رأيت ", "دخلت ", "خرجت ", "أتى ", "جاء رجل")


def _clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\u200f", "").replace("\u200e", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_sanad_matn(arabic_text: str) -> Optional[Tuple[str, str]]:
    """Split only strictly verified 2-quote hadiths into pure (sanad, matn)."""
    if arabic_text.count('"') != 2:
        return None
    q1 = arabic_text.find('"')
    q2 = arabic_text.find('"', q1 + 1)
    sanad = _clean_text(arabic_text[:q1])
    matn = _clean_text(arabic_text[q1 + 1 : q2])
    after = _clean_text(arabic_text[q2 + 1 :])
    if re.sub(r"[\s\.\،\؛]", "", after):
        return None
    if not (15 <= len(sanad) <= 280) or "." in sanad:
        return None
    if len(matn.split()) < 5 or len(matn) < 25:
        return None
    sanad_plain = factorize(sanad)[0]
    if not any(sanad_plain.startswith(p) for p in SANAD_START):
        return None
    if any(bad in sanad_plain for bad in NON_PURE_SANAD):
        return None
    return sanad, matn


def _format_prompt(question: str, hadith_input: str, strip_input_diacritics: bool) -> str:
    q_txt = factorize(question)[0] if strip_input_diacritics else question
    h_txt = factorize(hadith_input)[0] if strip_input_diacritics else hadith_input
    return f"السؤال: {q_txt}\n{h_txt}\nالجواب:"


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Generate verified Stage 3 Hadith Q&A dataset.")
    parser.add_argument(
        "--input_json",
        default="../hadith_data_tokenizers/hadith_data/train.json",
    )
    parser.add_argument("--output_dir", default="data/stage3_hadith")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--plain_input_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    in_path = resolve_path(args.input_json)
    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(in_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    indices = list(range(len(records)))
    rng.shuffle(indices)
    val_cut = int(len(indices) * args.val_ratio)
    val_set = set(indices[:val_cut])

    train_items: List[dict] = []
    val_items: List[dict] = []
    stats = Counter()

    for idx, rec in enumerate(records):
        raw_text = _clean_text(rec.get("Arabic_Text") or "")
        if not raw_text or re.search(r"[A-Za-z]", raw_text):
            continue
        book_ar = BOOK_AR.get((rec.get("Book") or "").strip())
        chapter_ar = _clean_text(rec.get("Chapter_Title_Arabic") or "")
        grade_ar = GRADE_AR.get((rec.get("Grade") or "").strip())
        split = _split_sanad_matn(raw_text)

        target_list = val_items if idx in val_set else train_items

        def _add(task: str, question: str, hadith_in: str, answer: str) -> None:
            plain = rng.random() < args.plain_input_ratio
            target_list.append(
                {
                    "task": task,
                    "prompt": _format_prompt(question, hadith_in, plain),
                    "answer": f" {answer}",
                    "book": book_ar or "",
                }
            )
            stats[task] += 1

        # Choose full text or matn-only (when cleanly split) for Book / Chapter / Grade
        def _pick_input() -> str:
            if split is not None and rng.random() < 0.5:
                return split[1]
            return raw_text

        if grade_ar:
            _add("grade", rng.choice(GRADE_QUESTIONS), _pick_input(), grade_ar)
        if book_ar:
            _add("book", rng.choice(BOOK_QUESTIONS), _pick_input(), book_ar)
        if chapter_ar:
            _add("chapter", rng.choice(CHAPTER_QUESTIONS), _pick_input(), chapter_ar)
        if split is not None:
            sanad, matn = split
            _add("sanad", rng.choice(SANAD_QUESTIONS), matn, sanad)

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    train_path = os.path.join(out_dir, "train_qa.jsonl")
    val_path = os.path.join(out_dir, "val_qa.jsonl")
    with open(train_path, "w", encoding="utf-8") as tf:
        for item in train_items:
            tf.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as vf:
        for item in val_items:
            vf.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(train_items)} train Q&A and {len(val_items)} val Q&A to {out_dir}")
    print("Task counts:", dict(stats))


if __name__ == "__main__":
    main()

