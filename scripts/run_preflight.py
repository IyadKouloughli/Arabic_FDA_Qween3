"""CLI to run Section 13 preflight checks (offline small Qwen test or live GPU Qwen3 checkpoint)."""

import argparse
import torch

from _common import (
    build_offline_tiny_qwen,
    configure_utf8_stdio,
    parse_dtype,
    resolve_path,
)
from fda_qwen import QwenFDA, check_real_model, run_preflight_checks


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Run Section 13 FDA-Qwen3 preflight validation checks.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-4B")
    parser.add_argument("--offline_tiny", action="store_true", help="Run without downloading HF weights.")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn_implementation", default="sdpa")
    parser.add_argument(
        "--corpus_file",
        default="data/eval_datasets/hadith_gold.txt",
        help="Optional diacritized corpus lines for Checks 1-3 (up to 10,000 lines).",
    )
    parser.add_argument("--skip_real_model", action="store_true", help="Run only tokenizer + small test checks.")
    args = parser.parse_args()

    texts = None
    corpus_path = resolve_path(args.corpus_file)
    if args.corpus_file and corpus_path and __import__("os").path.isfile(corpus_path):
        with open(corpus_path, "r", encoding="utf-8") as f:
            texts = [ln.strip() for ln in f if ln.strip()][:10000]
        print(f"[Preflight] Loaded {len(texts)} corpus lines from {corpus_path}")

    if args.offline_tiny:
        tok, base_lm = build_offline_tiny_qwen()
        run_preflight_checks(tok, texts=texts)
        tiny_fda = QwenFDA(lm=base_lm, dtype=torch.float32, lm_chunk_size=4)
        check_real_model(tiny_fda, tok)
        print("[Preflight] Offline tiny Section 13 checks 1-9 PASSED.")
        return

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    run_preflight_checks(tok, texts=texts)
    print("[Preflight] Tokenizer + small test model Checks 1-9 PASSED.")

    if not args.skip_real_model:
        dt = parse_dtype(args.dtype)
        model = QwenFDA(
            name=args.model_name,
            dtype=dt,
            load_in_4bit=args.load_in_4bit,
            attn_implementation=args.attn_implementation,
        )
        if not args.load_in_4bit and torch.cuda.is_available():
            model = model.cuda()
        check_real_model(model, tok)
        print(f"[Preflight] Live real-model checks PASSED on {args.model_name}.")


if __name__ == "__main__":
    main()

