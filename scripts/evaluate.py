"""Evaluate QwenFDA checkpoint across unified_eval_datasets (+ optional plain perplexity drift)."""

import argparse
import json
import os
import time
from typing import Dict

import torch

from _common import (
    build_offline_tiny_qwen,
    configure_utf8_stdio,
    parse_dtype,
    resolve_path,
)
from fda_qwen import (
    QwenFDA,
    compute_der_wer,
    diacritize_long_text,
    eval_perplexity,
    factorize,
    load_fda_checkpoint,
)


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Benchmark QwenFDA DER/WER and LM perplexity.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default=None, help="Directory with fda_weights.pt (+ optional lora_adapter/).")
    parser.add_argument("--offline_tiny", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--attn_implementation", default="sdpa")
    parser.add_argument("--mode", choices=["causal", "prefix", "bidirectional"], default="causal")
    parser.add_argument("--eval_dir", default="data/eval_datasets")
    parser.add_argument("--datasets", nargs="+", default=["hadith", "tashkeela", "msa", "ashaar"])
    parser.add_argument("--include_quran", action="store_true", help="Include out-of-domain quran_gold.txt check.")
    parser.add_argument("--limit", type=int, default=0, help="Max sentences per dataset (0 = all).")
    parser.add_argument("--max_chunk_tokens", type=int, default=384)
    parser.add_argument("--eval_ppl", action="store_true", help="Also report held-out plain Arabic perplexity.")
    parser.add_argument("--ppl_file", default="data/eval_datasets/msa_raw.txt")
    parser.add_argument("--output_json", default="evaluation_results.json")
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available()
    if args.dtype == "auto":
        dt = torch.float32 if (args.offline_tiny or not has_cuda) else (torch.float16 if args.load_in_4bit else torch.bfloat16)
    else:
        dt = parse_dtype(args.dtype)

    if args.offline_tiny:
        tok, base_lm = build_offline_tiny_qwen()
        model = QwenFDA(lm=base_lm, dtype=dt)
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
        model = QwenFDA(
            name=args.model_name,
            dtype=dt,
            load_in_4bit=args.load_in_4bit,
            attn_implementation=args.attn_implementation,
        )
        if not args.load_in_4bit and has_cuda:
            model = model.cuda()

    if args.checkpoint:
        ckpt_dir = resolve_path(args.checkpoint)
        meta = load_fda_checkpoint(model, ckpt_dir, is_trainable=False)
        print(f"[Eval] Loaded FDA checkpoint from {ckpt_dir} (meta={meta})")
    model.eval()

    ds_names = list(args.datasets)
    if args.include_quran and "quran" not in ds_names:
        ds_names.append("quran")

    eval_dir = resolve_path(args.eval_dir)
    results: Dict[str, dict] = {}
    for ds in ds_names:
        gold_path = os.path.join(eval_dir, f"{ds}_gold.txt")
        raw_path = os.path.join(eval_dir, f"{ds}_raw.txt")
        if not os.path.isfile(gold_path):
            print(f"[Eval] Skipping missing dataset: {gold_path}")
            continue
        with open(gold_path, "r", encoding="utf-8") as gf:
            gold_lines = [l.strip() for l in gf if l.strip()]
        if os.path.isfile(raw_path):
            with open(raw_path, "r", encoding="utf-8") as rf:
                raw_lines = [l.strip() for l in rf if l.strip()]
        else:
            raw_lines = [factorize(gl)[0] for gl in gold_lines]

        if args.limit > 0:
            gold_lines = gold_lines[: args.limit]
            raw_lines = raw_lines[: args.limit]

        t0 = time.time()
        preds = [
            diacritize_long_text(model, tok, rl, mode=args.mode, max_chunk_tokens=args.max_chunk_tokens)
            for rl in raw_lines
        ]
        m = compute_der_wer(list(zip(gold_lines, preds)))
        m["sentences"] = len(gold_lines)
        m["elapsed_sec"] = round(time.time() - t0, 2)
        results[ds] = m
        print(
            f"[{ds:10s}] n={m['sentences']:3d} "
            f"DER={m['der']*100:6.2f}% DER-NC={m['der_no_case']*100:6.2f}% "
            f"WER={m['wer']*100:6.2f}% WER-NC={m['wer_no_case']*100:6.2f}% "
            f"({m['elapsed_sec']}s)"
        )

    if args.eval_ppl:
        ppl_path = resolve_path(args.ppl_file)
        if os.path.isfile(ppl_path):
            with open(ppl_path, "r", encoding="utf-8") as pf:
                ppl_lines = [l.strip() for l in pf if l.strip()]
            if args.limit > 0:
                ppl_lines = ppl_lines[: args.limit]
            results["perplexity"] = eval_perplexity(model, tok, ppl_lines, max_seq_len=args.max_chunk_tokens)
            print(f"[Perplexity] {results['perplexity']}")

    out_path = resolve_path(args.output_json)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as of:
        json.dump(results, of, indent=2, ensure_ascii=False)
    print(f"[Eval] Saved report to {out_path}")


if __name__ == "__main__":
    main()

