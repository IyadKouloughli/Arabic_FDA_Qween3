"""Surface/diacritic factorization, last-completing-token slot alignment, encoding, and collation."""

import unicodedata
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

from .constants import (
    CHAR2ID,
    COMBO2ID,
    ID2MARKS,
    MAX_SLOTS,
    N_CLS,
    OTHER,
    OTHER_IN,
    TATWEEL,
    UNK_IN,
    is_mark,
)


def get_pad_id(tok) -> int:
    """Return tokenizer pad token id, falling back to eos_token_id or 0."""
    if getattr(tok, "pad_token_id", None) is not None:
        return int(tok.pad_token_id)
    if getattr(tok, "eos_token_id", None) is not None:
        return int(tok.eos_token_id)
    return 0


def get_sep_id(tok) -> int:
    """Return separator token id, preferring sep -> <|endoftext|> -> eos (never <|im_end|>)."""
    if getattr(tok, "sep_token_id", None) is not None:
        return int(tok.sep_token_id)
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    if "<|endoftext|>" in vocab:
        return int(vocab["<|endoftext|>"])
    eos = getattr(tok, "eos_token_id", None)
    if eos is not None and int(eos) != vocab.get("<|im_end|>"):
        return int(eos)
    return get_pad_id(tok)


def get_control_ids(tok) -> Set[int]:
    """Return all special/control token ids (e.g. <|im_start|>, <|im_end|>, <think>, </think>)."""
    ids: Set[int] = set()
    for x in getattr(tok, "all_special_ids", []) or []:
        if x is not None:
            ids.add(int(x))
    added = getattr(tok, "added_tokens_decoder", None)
    if isinstance(added, dict):
        ids.update(int(k) for k in added.keys())
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for cand in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        if cand in vocab:
            ids.add(int(vocab[cand]))
    return ids


def get_stop_ids(tok, model=None) -> Set[int]:
    """Return generation stop token ids (tokenizer/config eos + Qwen3 special stop tokens)."""
    ids: Set[int] = set()
    cfg_eos = getattr(getattr(getattr(model, "lm", None), "config", None), "eos_token_id", None)
    for src in (getattr(tok, "eos_token_id", None), cfg_eos):
        if isinstance(src, (list, tuple, set)):
            ids.update(int(x) for x in src if x is not None)
        elif src is not None:
            ids.add(int(src))
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for cand in ("<|endoftext|>", "<|im_end|>"):
        if cand in vocab:
            ids.add(int(vocab[cand]))
    return ids


def factorize(text: str) -> Tuple[str, List[int]]:
    """Split diacritized/plain Arabic text into NFC surface characters and per-char class ids."""
    text = unicodedata.normalize("NFC", text)
    surface: List[str] = []
    marks: List[Set[str]] = []
    for ch in text:
        if ch == TATWEEL:
            continue
        if is_mark(ch):
            if surface:
                marks[-1].add(ch)
        else:
            surface.append(ch)
            marks.append(set())
    return "".join(surface), [COMBO2ID.get(frozenset(m), OTHER) for m in marks]


def rebuild_text(surface: str, cls_ids: Sequence[int]) -> str:
    """Re-attach canonical Unicode diacritic marks onto a surface string."""
    return "".join(
        ch + (ID2MARKS[c] if 0 <= c < N_CLS else "")
        for ch, c in zip(surface, cls_ids)
    )


def align_slots(tok, surface: str, max_slots: int = MAX_SLOTS) -> Tuple[List[int], List[List[int]]]:
    """Tokenize surface and assign each non-whitespace char to the last-completing token."""
    enc = tok(surface, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    owner = [-1] * len(surface)
    for t, (a, b) in enumerate(offs):
        for c in range(a, b):
            if not surface[c].isspace():
                # Last-completing token wins so split UTF-8 letters match incremental decoding
                owner[c] = t
    token_chars: List[List[int]] = [[] for _ in range(len(offs))]
    for c, t in enumerate(owner):
        if t >= 0 and len(token_chars[t]) < max_slots:
            token_chars[t].append(c)
    return list(ids), token_chars


def encode(
    tok, text: str, max_slots: int = MAX_SLOTS, plain: bool = False
) -> Tuple[List[int], List[List[int]], List[List[int]], List[List[int]]]:
    """Encode a text line into (input_ids, in_slots, labels, char_ids)."""
    surface, cls = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    ctrl_ids = get_control_ids(tok)
    in_slots, labels, chars = [], [], []
    for tid, own in zip(ids, token_chars):
        if tid in ctrl_ids:
            in_slots.append([0])
            labels.append([])
            chars.append([0])
        elif own:
            ch_ids = [CHAR2ID.get(surface[c], 1) for c in own]
            in_slots.append([
                UNK_IN if (plain or ch_id < 2) else (OTHER_IN if cls[c] == OTHER else cls[c] + 1)
                for c, ch_id in zip(own, ch_ids)
            ])
            labels.append([
                -100 if (plain or cls[c] == OTHER or ch_id < 2) else cls[c]
                for c, ch_id in zip(own, ch_ids)
            ])
            chars.append(ch_ids)
        else:
            in_slots.append([UNK_IN])
            labels.append([])
            chars.append([0])
    return ids, in_slots, labels, chars


def encode_prefix_pair(
    tok, text: str, sep_id: Optional[int] = None, max_slots: int = MAX_SLOTS
) -> Tuple[List[int], List[List[int]], List[List[int]], List[List[int]], List[int]]:
    """Build optional [plain prefix] + [sep] + [diacritized target] 5-tuple."""
    if sep_id is None:
        sep_id = get_sep_id(tok)
    p_ids, p_in, p_lab, p_ch = encode(tok, text, max_slots=max_slots, plain=True)
    if not p_ids:
        return [], [], [], [], []
    t_ids, t_in, t_lab, t_ch = encode(tok, text, max_slots=max_slots, plain=False)
    ids = p_ids + [sep_id] + t_ids
    in_slots = p_in + [[UNK_IN]] + t_in
    labels = p_lab + [[]] + t_lab
    chars = p_ch + [[0]] + t_ch
    lm_mask = [0] * (len(p_ids) + 1) + [1] * len(t_ids)
    return ids, in_slots, labels, chars, lm_mask


def collate(
    batch: Sequence[tuple], pad_id: int, max_slots: int = MAX_SLOTS
) -> Dict[str, torch.Tensor]:
    """Collate 4-tuple or 5-tuple encoded sequences into padded batch tensors."""
    batch = [b for b in batch if len(b[0]) > 0]
    if not batch:
        raise ValueError("Empty batch after filtering blank examples.")
    arity = len(batch[0])
    if any(len(b) != arity for b in batch) or arity not in (4, 5):
        raise ValueError("Batch items must all be 4-tuples or all 5-tuples.")

    L = max(len(b[0]) for b in batch)
    B = len(batch)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn = torch.zeros(B, L, dtype=torch.long)
    diac_in = torch.zeros(B, L, max_slots, dtype=torch.long)
    char_ids = torch.zeros(B, L, max_slots, dtype=torch.long)
    diac_lab = torch.full((B, L, max_slots), -100, dtype=torch.long)
    has_lm_mask = arity == 5
    lm_labels = torch.full((B, L), -100, dtype=torch.long) if has_lm_mask else None

    for i, item in enumerate(batch):
        ids, sl, lb, ch = item[:4]
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn[i, :n] = 1
        if has_lm_mask:
            m = torch.tensor(item[4], dtype=torch.bool)
            lm_labels[i, :n] = torch.where(m, input_ids[i, :n], -100)
        for t in range(n):
            k = len(sl[t])
            diac_in[i, t, :k] = torch.tensor(sl[t], dtype=torch.long)
            char_ids[i, t, :k] = torch.tensor(ch[t], dtype=torch.long)
            if lb[t]:
                diac_lab[i, t, : len(lb[t])] = torch.tensor(lb[t], dtype=torch.long)

    out = dict(
        input_ids=input_ids,
        attention_mask=attn,
        diac_in=diac_in,
        char_ids=char_ids,
        diac_labels=diac_lab,
    )
    if has_lm_mask:
        out["lm_labels"] = lm_labels
    return out

