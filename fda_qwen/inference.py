"""KV-cached causal/prefix diacritization, bidirectional inference, and constrained generation."""

import contextlib
import re
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from .constants import CHAR2ID, ID2MARKS, MAX_SLOTS, N_CLS, UNK_IN, is_mark
from .factorize import (
    align_slots,
    collate,
    encode,
    factorize,
    get_control_ids,
    get_pad_id,
    get_sep_id,
    get_stop_ids,
    rebuild_text,
)
from .model import QwenFDA, _autocast_enabled


def _infer_autocast_ctx(model: QwenFDA, device: torch.device):
    """Wrap CUDA inference in compute-dtype autocast for 4-bit/reduced-precision models."""
    if _autocast_enabled(device.type):
        return contextlib.nullcontext()
    qcfg = getattr(getattr(model.lm, "config", None), "quantization_config", None)
    q_dtype = getattr(qcfg, "bnb_4bit_compute_dtype", None)
    if device.type == "cuda" and isinstance(q_dtype, torch.dtype) and q_dtype != torch.float32:
        return torch.amp.autocast("cuda", dtype=q_dtype)
    lm_dtype = next((p.dtype for p in model.lm.parameters() if p.is_floating_point()), torch.float32)
    if device.type == "cuda" and lm_dtype in (torch.float16, torch.bfloat16):
        return torch.amp.autocast("cuda", dtype=lm_dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def _predict_token_slots(
    model: QwenFDA,
    ctx_t: torch.Tensor,
    char_row: List[int],
    n_real: int,
    max_slots: int = MAX_SLOTS,
) -> Tuple[torch.Tensor, Dict[int, int]]:
    ar_slots = [s for s, ch in enumerate(char_row) if ch >= 2]
    diac_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=ctx_t.device)
    diac_t[0, 0, :n_real] = UNK_IN
    preds_map: Dict[int, int] = {}
    if ar_slots:
        s_idx = torch.tensor(ar_slots, dtype=torch.long, device=ctx_t.device)
        c_idx = torch.tensor([char_row[s] for s in ar_slots], dtype=torch.long, device=ctx_t.device)
        logits = model.head_logits(ctx_t.expand(len(ar_slots), -1), s_idx, c_idx)
        preds = logits.argmax(dim=-1)
        diac_t[0, 0, s_idx] = preds + 1
        for s, p in zip(ar_slots, preds.tolist()):
            preds_map[s] = p
    return diac_t, preds_map


@torch.no_grad()
def _decode_token_sequence(
    model: QwenFDA,
    surface: str,
    ids: List[int],
    token_chars: List[List[int]],
    h_prev: torch.Tensor,
    past,
    max_slots: int = MAX_SLOTS,
) -> str:
    device = next(model.parameters()).device
    L = len(ids)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    emb = model.lm.get_input_embeddings()(input_ids)
    out_cls = [0] * len(surface)
    for t, own in enumerate(token_chars):
        char_row = [CHAR2ID.get(surface[c], 1) for c in own] if own else [0]
        n_real = len(char_row)
        diac_t, preds_map = _predict_token_slots(
            model,
            h_prev + model._tok_feat(emb[:, t]),
            char_row,
            n_real,
            max_slots,
        )
        for s, p in preds_map.items():
            out_cls[own[s]] = p
        if t + 1 < L:
            ch_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=device)
            ch_t[0, 0, :n_real] = torch.tensor(char_row, dtype=torch.long, device=device)
            x_t = emb[:, t : t + 1] + model.fda(diac_t, ch_t).to(emb.dtype)
            _, h_t, past = model._run_backbone(x_t, past_key_values=past, use_cache=True)
            h_prev = h_t[:, 0]
    return rebuild_text(surface, out_cls)


@torch.no_grad()
def diacritize_causal(
    model: QwenFDA, tok, text: str, max_slots: int = MAX_SLOTS
) -> str:
    """Diacritize a sentence left-to-right in one O(L) KV-cached pass."""
    model.eval()
    device = next(model.parameters()).device
    surface, _ = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    if not ids:
        return surface
    h_prev = torch.zeros(1, model.lm.config.hidden_size, dtype=torch.float32, device=device)
    with _infer_autocast_ctx(model, device):
        return _decode_token_sequence(model, surface, ids, token_chars, h_prev, None, max_slots)


@torch.no_grad()
def diacritize_prefix(
    model: QwenFDA,
    tok,
    text: str,
    sep_id: Optional[int] = None,
    max_slots: int = MAX_SLOTS,
) -> str:
    """Optional right-context inference using [plain prefix] + [sep_id] KV prefill."""
    model.eval()
    device = next(model.parameters()).device
    if sep_id is None:
        sep_id = get_sep_id(tok)
    surface, _ = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    if not ids:
        return surface
    p_ids, p_in, _, p_ch = encode(tok, surface, max_slots=max_slots, plain=True)
    pref_batch = collate(
        [(p_ids + [sep_id], p_in + [[UNK_IN]], [[] for _ in range(len(p_ids) + 1)], p_ch + [[0]])],
        get_pad_id(tok),
        max_slots=max_slots,
    )
    with _infer_autocast_ctx(model, device):
        pref_ids = pref_batch["input_ids"].to(device)
        pref_emb = model.lm.get_input_embeddings()(pref_ids)
        pref_x = pref_emb + model.fda(
            pref_batch["diac_in"].to(device), pref_batch["char_ids"].to(device)
        ).to(pref_emb.dtype)
        _, h_pref, past = model._run_backbone(pref_x, use_cache=True)
        return _decode_token_sequence(model, surface, ids, token_chars, h_pref[:, -1], past, max_slots)


@torch.no_grad()
def diacritize_bidirectional(
    model: QwenFDA, tok, text: str, max_slots: int = MAX_SLOTS
) -> str:
    """Optional single-pass bidirectional inference with UNK_IN inputs."""
    model.eval()
    device = next(model.parameters()).device
    surface, _ = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    if not ids:
        return surface
    p_ids, p_in, p_lab, p_ch = encode(tok, surface, max_slots=max_slots, plain=True)
    batch = collate([(p_ids, p_in, p_lab, p_ch)], get_pad_id(tok), max_slots=max_slots)
    batch = {k: v.to(device) for k, v in batch.items()}
    with _infer_autocast_ctx(model, device):
        ctx = model(**batch, mode="bidirectional")["ctx"]
        out_cls = [0] * len(surface)
        for t, own in enumerate(token_chars):
            char_row = [CHAR2ID.get(surface[c], 1) for c in own] if own else [0]
            _, preds_map = _predict_token_slots(
                model, ctx[:, t], char_row, len(char_row), max_slots
            )
            for s, p in preds_map.items():
                out_cls[own[s]] = p
    return rebuild_text(surface, out_cls)


@torch.no_grad()
def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> int:
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    logits = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return int(sorted_idx.gather(-1, picked).item())
    return int(torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).item())


@torch.no_grad()
def generate_diacritized(
    model: QwenFDA,
    tok,
    prompt: str,
    max_new_tokens: int = 32,
    max_slots: int = MAX_SLOTS,
    plain_prompt: Optional[bool] = None,
    stop_ids: Optional[Set[int]] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    chat: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Autoregressively generate continuation tokens together with predicted slot diacritics."""
    model.eval()
    if plain_prompt is None:
        plain_prompt = bool(chat) or not any(is_mark(c) for c in prompt)
    device = next(model.parameters()).device
    _, _, lm_head = model._lm_parts()
    lm_dtype = next((p.dtype for p in lm_head.parameters()), next(model.parameters()).dtype)
    used_chat = False
    prompt_in = prompt
    if chat and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            prompt_in = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            prompt_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        used_chat = True
    p_ids, p_in, p_lab, p_ch = encode(tok, prompt_in, max_slots=max_slots, plain=plain_prompt)
    if not p_ids:
        cfg_bos = getattr(model.lm.config, "bos_token_id", None)
        bos = (
            tok.bos_token_id
            if getattr(tok, "bos_token_id", None) is not None
            else (cfg_bos if cfg_bos is not None else get_pad_id(tok))
        )
        p_ids, p_in, p_lab, p_ch = [int(bos)], [[UNK_IN]], [[]], [[0]]
    batch = collate([(p_ids, p_in, p_lab, p_ch)], get_pad_id(tok), max_slots=max_slots)
    if stop_ids is None:
        stop_ids = get_stop_ids(tok, model)

    gen_ids: List[int] = []
    prev_clean = ""
    pieces = [] if used_chat else [prompt]
    ctrl_ids = get_control_ids(tok)
    with _infer_autocast_ctx(model, device):
        emb = model.lm.get_input_embeddings()(batch["input_ids"].to(device))
        x = emb + model.fda(batch["diac_in"].to(device), batch["char_ids"].to(device)).to(emb.dtype)
        last_hidden, h_feat, past = model._run_backbone(x, use_cache=True)
        h_prev = h_feat[:, -1]
        for _ in range(max_new_tokens):
            step_logits = lm_head(last_hidden[:, -1, :].to(lm_dtype))
            next_id = _sample_next_token(step_logits, temperature=temperature, top_p=top_p)
            if next_id in stop_ids:
                break
            gen_ids.append(next_id)
            curr_clean = tok.decode(
                gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ).rstrip("\ufffd")
            if len(curr_clean) > len(prev_clean):
                new_piece = curr_clean[len(prev_clean) :]
                prev_clean = curr_clean
            else:
                new_piece = ""
            next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
            emb_next = model.lm.get_input_embeddings()(next_t)
            if next_id in ctrl_ids:
                diac_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=device)
                ch_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=device)
                if new_piece:
                    pieces.append(new_piece)
            else:
                non_ws = [c for c in new_piece if not c.isspace()][:max_slots]
                char_row = [CHAR2ID.get(c, 1) for c in non_ws] if non_ws else [0]
                n_real = len(char_row)
                diac_t, preds_map = _predict_token_slots(
                    model, h_prev + model._tok_feat(emb_next[:, 0]), char_row, n_real, max_slots
                )
                if new_piece:
                    non_ws_idx, rebuilt = 0, []
                    for ch in new_piece:
                        if not ch.isspace() and non_ws_idx < n_real:
                            c_pred = preds_map.get(non_ws_idx, 0)
                            rebuilt.append(ch + (ID2MARKS[c_pred] if 0 <= c_pred < N_CLS else ""))
                            non_ws_idx += 1
                        else:
                            rebuilt.append(ch)
                    pieces.append("".join(rebuilt))
                ch_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=device)
                ch_t[0, 0, :n_real] = torch.tensor(char_row, dtype=torch.long, device=device)
            x_next = emb_next + model.fda(diac_t, ch_t).to(emb_next.dtype)
            last_hidden, h_t, past = model._run_backbone(x_next, past_key_values=past, use_cache=True)
            h_prev = h_t[:, 0]
    return "".join(pieces)


@torch.no_grad()
def diacritize_long_text(
    model: QwenFDA,
    tok,
    text: str,
    mode: str = "causal",
    max_chunk_tokens: int = 384,
    max_slots: int = MAX_SLOTS,
    sep_id: Optional[int] = None,
) -> str:
    """Diacritize arbitrary-length text, splitting on clause/word spans only if > max_chunk_tokens."""
    fn = {
        "causal": lambda s: diacritize_causal(model, tok, s, max_slots=max_slots),
        "prefix": lambda s: diacritize_prefix(model, tok, s, sep_id=sep_id, max_slots=max_slots),
        "bidirectional": lambda s: diacritize_bidirectional(model, tok, s, max_slots=max_slots),
    }[mode]

    surface, _ = factorize(text)
    if not surface:
        return surface
    tok_ids = tok(surface, add_special_tokens=False)["input_ids"]
    if len(tok_ids) <= max_chunk_tokens:
        return fn(surface)

    # Split at exact whitespace-delimited word spans while preserving exact inter-word gap strings
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", surface)]
    if not spans:
        return surface

    out_parts: List[str] = []
    if spans[0][0] > 0:
        out_parts.append(surface[: spans[0][0]])

    chunk_start_idx = 0
    idx = 0
    while idx < len(spans):
        chunk_s = surface[spans[chunk_start_idx][0] : spans[idx][1]]
        end_word = surface[spans[idx][0] : spans[idx][1]]
        at_punct = end_word[-1] in (".", "،", "؛", "!", "؟", ":")
        too_many_words = (idx - chunk_start_idx + 1) >= 45
        need_flush = (idx == len(spans) - 1) or too_many_words or (at_punct and (idx - chunk_start_idx + 1) >= 15)
        if not need_flush:
            idx += 1
            continue
        # Ensure token count fits max_chunk_tokens by binary backing off if a span has very long words
        end_i = idx
        while end_i > chunk_start_idx:
            sub = surface[spans[chunk_start_idx][0] : spans[end_i][1]]
            if len(tok(sub, add_special_tokens=False)["input_ids"]) <= max_chunk_tokens:
                break
            end_i -= 1
        seg = surface[spans[chunk_start_idx][0] : spans[end_i][1]]
        out_parts.append(fn(seg))
        if end_i + 1 < len(spans):
            out_parts.append(surface[spans[end_i][1] : spans[end_i + 1][0]])
        elif spans[end_i][1] < len(surface):
            out_parts.append(surface[spans[end_i][1] :])
        chunk_start_idx = end_i + 1
        idx = chunk_start_idx
    return "".join(out_parts)

