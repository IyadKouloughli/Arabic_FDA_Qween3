"""Split train.json into shards and verify sanad/matn extraction using Gemini API as a Hadith expert."""

import argparse
import glob
import json
import os
import random
import re
import time
from collections import Counter
from typing import Dict, List, Optional

from _common import configure_utf8_stdio, resolve_path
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

SYSTEM_PROMPT = """أنت عالم متخصص في علم الحديث النبوي الشريف (الإسناد والمتن).
مهمتك: قراءة كل حديث عربي وإخراج السند (سلسلة الرواة إلى منتهى الإسناد مثل: قال رسول الله صلى الله عليه وسلم) والمتن (نص الحديث النبوي نفسه) حرفياً كما وردا في النص تماماً دون أي تغيير أو حذف أو إضافة أو تعديل في الحروف أو التشكيل.

قواعد صارمة:
1. يجب أن يكون كل من "sanad" و"matn" نصاً حرفياً مطابقاً تماماً (substring) لما ورد في الحديث الأصلي.
2. إذا احتوى النص على أكثر من إسناد ومتن متداخلين (سند ثم متن ثم سند ثم متن)، أو لم يكن فيه متن مستقل واضح (أقل من 5 كلمات)، أو تعذر الفصل بدقة، فاجعل "status": "skip".
3. أجب بصيغة JSON فقط: مصفوفة من الكائنات، لكل عنصر:
   {"id": <int>, "status": "ok" | "skip", "sanad": "<النص الحرفي للسند>", "matn": "<النص الحرفي للمتن>"}
"""


def split_into_shards(input_json: str, shard_dir: str, shard_size: int = 1000) -> int:
    os.makedirs(shard_dir, exist_ok=True)
    with open(input_json, "r", encoding="utf-8") as f:
        records = json.load(f)
    n_shards = (len(records) + shard_size - 1) // shard_size
    for i in range(n_shards):
        chunk = records[i * shard_size : (i + 1) * shard_size]
        out_path = os.path.join(shard_dir, f"shard_{i:02d}.json")
        with open(out_path, "w", encoding="utf-8") as sf:
            json.dump(chunk, sf, ensure_ascii=False, indent=2)
    print(f"Split {len(records)} records into {n_shards} shards in {shard_dir}")
    return n_shards


def _verify_verbatim(raw_text: str, sanad: str, matn: str) -> bool:
    """Ensure LLM output is an exact verbatim substring of raw_text with sanad before matn."""
    if not sanad or not matn:
        return False
    s_pos = raw_text.find(sanad)
    m_pos = raw_text.find(matn)
    if s_pos == -1 or m_pos == -1 or s_pos >= m_pos:
        return False
    if len(matn.split()) < 5:
        return False
    return True


def _call_gemini_batch(client, model_name: str, batch: List[Dict]) -> List[Dict]:
    items_txt = "\n\n".join(
        f"[ID={item['id']}]\n{item['text']}" for item in batch
    )
    user_msg = f"افصل السند والمتن لكل حديث من الأحاديث التالية:\n\n{items_txt}"
    resp = client.models.generate_content(
        model=model_name,
        contents=user_msg,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "temperature": 0.0,
        },
    )
    return json.loads(resp.text)


def process_shard(
    shard_path: str,
    out_jsonl: str,
    api_key: str,
    model_name: str = "gemini-3.5-flash-lite",
    batch_size: int = 10,
    sleep_sec: float = 4.5,
) -> None:
    try:
        from google import genai
    except ImportError as exc:
        raise SystemExit("Install the Gemini SDK first: pip install -q google-genai") from exc

    client = genai.Client(api_key=api_key)
    with open(shard_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    done_ids = set()
    if os.path.isfile(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as existing:
            for ln in existing:
                if ln.strip():
                    done_ids.add(json.loads(ln)["record_idx"])
        print(f"[Resume] Found {len(done_ids)} already processed records in {out_jsonl}")

    pending = []
    for idx, rec in enumerate(records):
        if idx in done_ids:
            continue
        raw = _clean_text(rec.get("Arabic_Text") or "")
        if not raw or re.search(r"[A-Za-z]", raw):
            continue
        pending.append({"id": idx, "text": raw, "rec": rec})

    print(f"Processing {len(pending)} pending records from {shard_path}...")
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    ok_count = skip_count = fail_count = 0

    with open(out_jsonl, "a", encoding="utf-8") as out_f:
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            by_id = {b["id"]: b for b in batch}
            results = None
            for attempt, wait_sec in enumerate([10, 20, 40, 60, 90, 120, 180, 180], start=1):
                try:
                    results = _call_gemini_batch(client, model_name, batch)
                    break
                except Exception as exc:
                    print(f"[Warn] Batch {i} attempt {attempt} failed ({exc}); sleeping {wait_sec}s...")
                    time.sleep(wait_sec)
            if results is None:
                print(f"[Skip-Batch] Batch {i} still unavailable after retries; continuing to next batch.")
                continue

            for res in results:
                rid = res.get("id")
                if rid not in by_id:
                    continue
                item = by_id[rid]
                raw = item["text"]
                rec = item["rec"]
                sanad = _clean_text(res.get("sanad") or "")
                matn = _clean_text(res.get("matn") or "")
                status = res.get("status", "skip")

                valid = status == "ok" and _verify_verbatim(raw, sanad, matn)
                if valid:
                    ok_count += 1
                elif status == "skip":
                    skip_count += 1
                else:
                    fail_count += 1

                row = {
                    "record_idx": rid,
                    "book_ar": BOOK_AR.get((rec.get("Book") or "").strip(), ""),
                    "chapter_ar": _clean_text(rec.get("Chapter_Title_Arabic") or ""),
                    "grade_ar": GRADE_AR.get((rec.get("Grade") or "").strip(), ""),
                    "arabic_text": raw,
                    "sanad": sanad if valid else "",
                    "matn": matn if valid else "",
                    "verified_split": valid,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"  Batch {i // batch_size + 1}/{(len(pending) + batch_size - 1) // batch_size}: ok={ok_count}, skip={skip_count}, fail_verbatim={fail_count}")
            time.sleep(sleep_sec)


def build_qa_from_verified(
    verified_dir: str,
    qa_out_dir: str,
    val_ratio: float = 0.05,
    plain_input_ratio: float = 0.5,
    seed: int = 42,
) -> None:
    files = sorted(glob.glob(os.path.join(verified_dir, "verified_shard_*.jsonl")))
    if not files:
        raise SystemExit(f"No verified_shard_*.jsonl files found in {verified_dir}")
    rows = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rows.append(json.loads(ln))

    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    val_set = set(indices[: int(len(indices) * val_ratio)])

    train_items: List[Dict] = []
    val_items: List[Dict] = []
    stats = Counter()

    for idx, r in enumerate(rows):
        target = val_items if idx in val_set else train_items
        has_split = bool(r.get("verified_split") and r.get("sanad") and r.get("matn"))

        def _pick_in() -> str:
            if has_split and rng.random() < 0.5:
                return r["matn"]
            return r["arabic_text"]

        def _add(task: str, q: str, h_in: str, ans: str) -> None:
            plain = rng.random() < plain_input_ratio
            target.append(
                {
                    "task": task,
                    "prompt": _format_prompt(q, h_in, plain),
                    "answer": f" {ans}",
                    "book": r.get("book_ar", ""),
                }
            )
            stats[task] += 1

        if r.get("grade_ar"):
            _add("grade", rng.choice(GRADE_QUESTIONS), _pick_in(), r["grade_ar"])
        if r.get("book_ar"):
            _add("book", rng.choice(BOOK_QUESTIONS), _pick_in(), r["book_ar"])
        if r.get("chapter_ar"):
            _add("chapter", rng.choice(CHAPTER_QUESTIONS), _pick_in(), r["chapter_ar"])
        if has_split:
            _add("sanad", rng.choice(SANAD_QUESTIONS), r["matn"], r["sanad"])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    os.makedirs(qa_out_dir, exist_ok=True)
    for fname, items in [("train_qa_gemini.jsonl", train_items), ("val_qa_gemini.jsonl", val_items)]:
        out_p = os.path.join(qa_out_dir, fname)
        with open(out_p, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Built {len(train_items)} train + {len(val_items)} val Q&A items from {len(files)} shards -> {qa_out_dir}")
    print("Task counts:", dict(stats))


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Split train.json & verify sanad/matn with Gemini.")
    parser.add_argument(
        "--input_json",
        default=r"d:\iyad_kouloughli\iyad cours + projects\Ahadith paper\Arabic Morphology-Aware LLM\FDA + Base\hadith_data_tokenizers\hadith_data\train.json",
    )
    parser.add_argument("--shard_dir", default="data/hadith_shards")
    parser.add_argument("--out_dir", default="data/hadith_verified_gemini")
    parser.add_argument("--qa_out_dir", default="data/stage3_hadith")
    parser.add_argument("--shard_size", type=int, default=1000)
    parser.add_argument("--split_only", action="store_true")
    parser.add_argument("--build_qa", action="store_true", help="Convert verified_shard_*.jsonl into Stage 3 Q&A JSONL.")
    parser.add_argument("--shard", type=int, default=0, help="Shard index to process (e.g. 0 for shard_00.json).")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--sleep_sec", type=float, default=4.5, help="Delay between requests for free-tier RPM.")
    args = parser.parse_args()

    shard_dir = resolve_path(args.shard_dir)
    if args.split_only:
        split_into_shards(args.input_json, shard_dir, shard_size=args.shard_size)
        return
    if args.build_qa:
        build_qa_from_verified(resolve_path(args.out_dir), resolve_path(args.qa_out_dir))
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY environment variable first (from Google AI Studio).")

    shard_path = os.path.join(shard_dir, f"shard_{args.shard:02d}.json")
    out_jsonl = os.path.join(resolve_path(args.out_dir), f"verified_shard_{args.shard:02d}.jsonl")
    process_shard(
        shard_path=shard_path,
        out_jsonl=out_jsonl,
        api_key=api_key,
        model_name=args.model,
        batch_size=args.batch_size,
        sleep_sec=args.sleep_sec,
    )


if __name__ == "__main__":
    main()

