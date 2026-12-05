"""Shared CLI utilities: workspace path setup, dtype parsing, and offline tiny Qwen builder."""

import os
import sys
from typing import Tuple

import torch

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPTS_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_DIR)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


def configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def resolve_path(p: str) -> str:
    if os.path.isabs(p):
        return p
    if os.path.exists(p):
        return os.path.abspath(p)
    cand = os.path.join(PROJECT_DIR, p)
    return os.path.abspath(cand)


def parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = name.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name!r}")
    return mapping[key]


def build_offline_tiny_qwen(hidden_size: int = 64, num_layers: int = 6) -> Tuple[object, object]:
    """Build a small self-contained byte-level BPE tokenizer and Qwen proxy for offline smoke tests."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    try:
        from transformers import Qwen3Config as _Cfg, Qwen3ForCausalLM as _LM
    except ImportError:
        from transformers import Qwen2Config as _Cfg, Qwen2ForCausalLM as _LM

    def _bytes_to_unicode() -> dict:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, (chr(c) for c in cs)))

    b2u = _bytes_to_unicode()
    vocab = {"<|endoftext|>": 0, "<|im_end|>": 1}
    for b in range(256):
        vocab[b2u[b]] = len(vocab)

    merges = []

    def _add_word(w: str) -> None:
        syms = [b2u[b] for b in w.encode("utf-8")]
        while len(syms) > 1:
            pair = (syms[0], syms[1])
            ab = pair[0] + pair[1]
            if ab not in vocab:
                vocab[ab] = len(vocab)
                merges.append(pair)
            syms = [ab] + syms[2:]

    for w in ("كتب", "الولد", "كتابا", "كتاب", "ال", "الله", "ولد", "يكتب", "حديث", "محمد"):
        _add_word(w)

    # Partial merge across UTF-8 byte boundary ('ض' + first byte of 'ر') to exercise split letters
    m_dad = b2u[0xD8] + b2u[0xB6]
    m_part = m_dad + b2u[0xD8]
    for tok_s, pair in [(m_dad, (b2u[0xD8], b2u[0xB6])), (m_part, (m_dad, b2u[0xD8]))]:
        if tok_s not in vocab:
            vocab[tok_s] = len(vocab)
            merges.append(pair)

    tok_obj = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok_obj.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_obj.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )

    cfg = _Cfg(
        vocab_size=len(tok),
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        _attn_implementation="sdpa",
    )
    base_lm = _LM(cfg)
    return tok, base_lm

