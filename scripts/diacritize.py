"""Inference CLI for Arabic diacritization and diacritized autoregressive generation."""

import argparse
import torch

from _common import (
    build_offline_tiny_qwen,
    configure_utf8_stdio,
    parse_dtype,
    resolve_path,
)
from fda_qwen import (
    QwenFDA,
    diacritize_long_text,
    generate_diacritized,
    load_fda_checkpoint,
)


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Diacritize Arabic text or generate diacritized continuations.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--offline_tiny", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--mode", choices=["causal", "prefix", "bidirectional"], default="causal")
    parser.add_argument("--text", default=None, help="Direct input text to diacritize.")
    parser.add_argument("--input_file", default=None)
    parser.add_argument("--output_file", default=None)
    parser.add_argument("--generate_prompt", default=None, help="Autoregressively continue + diacritize prompt.")
    parser.add_argument("--plain_prompt", action="store_true")
    parser.add_argument("--chat", action="store_true", help="Format --generate_prompt with Qwen3 chat template.")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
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
            attn_implementation="sdpa",
        )
        if not args.load_in_4bit and has_cuda:
            model = model.cuda()

    if args.checkpoint:
        load_fda_checkpoint(model, resolve_path(args.checkpoint), is_trainable=False)
    model.eval()

    if args.generate_prompt is not None:
        out = generate_diacritized(
            model,
            tok,
            args.generate_prompt,
            max_new_tokens=args.max_new_tokens,
            plain_prompt=args.plain_prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            chat=args.chat,
        )
        print(out)
        return

    if args.text is not None:
        print(diacritize_long_text(model, tok, args.text, mode=args.mode))
        return

    if args.input_file:
        in_path = resolve_path(args.input_file)
        with open(in_path, "r", encoding="utf-8") as f:
            lines = [ln.rstrip("\r\n") for ln in f]
        preds = [
            diacritize_long_text(model, tok, ln, mode=args.mode) if ln.strip() else ""
            for ln in lines
        ]
        if args.output_file:
            out_path = resolve_path(args.output_file)
            with open(out_path, "w", encoding="utf-8") as f:
                for p in preds:
                    f.write(p + "\n")
            print(f"Wrote {len(preds)} lines to {out_path}")
        else:
            for p in preds:
                print(p)
        return

    print("Provide --text, --input_file, or --generate_prompt.")


if __name__ == "__main__":
    main()

