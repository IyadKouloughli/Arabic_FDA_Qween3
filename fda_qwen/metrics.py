"""Evaluation metrics: word-grouped Arabic DER/WER (+- case endings) and LM perplexity."""

import math
from typing import Dict, Iterable, Sequence, Tuple

import torch

from .constants import CHAR2ID, OTHER
from .factorize import collate, encode, factorize, get_pad_id
from .inference import _infer_autocast_ctx


def compute_der_wer(pairs: Sequence[Tuple[str, str]]) -> Dict[str, float]:
    """Compute Arabic-letter DER and WER with and without case endings."""
    tot_c = cor_c = tot_w = cor_w = 0
    tot_c_nc = cor_c_nc = tot_w_nc = cor_w_nc = 0

    for gold_text, pred_text in pairs:
        g_surf, g_cls = factorize(gold_text)
        p_surf, p_cls = factorize(pred_text)
        assert g_surf == p_surf, f"Surface mismatch: {g_surf!r} vs {p_surf!r}"

        words, cur = [], []
        for idx, ch in enumerate(g_surf):
            if CHAR2ID.get(ch, 1) >= 2:
                cur.append(idx)
            elif cur:
                words.append(cur)
                cur = []
        if cur:
            words.append(cur)

        for w in words:
            eval_idx = [i for i in w if g_cls[i] != OTHER]
            if not eval_idx:
                continue
            tot_c += len(eval_idx)
            matches = [p_cls[i] == g_cls[i] for i in eval_idx]
            cor_c += sum(matches)
            tot_w += 1
            cor_w += int(all(matches))

            # Without case endings: skip penultimate letter when tanwin fath precedes bare ا or ى
            if (
                len(w) >= 2
                and g_surf[w[-1]] in ("ا", "ى")
                and g_cls[w[-1]] == 0
                and g_cls[w[-2]] in (6, 12)
            ):
                case_pos = w[-2]
            else:
                case_pos = w[-1]
            stem_idx = [i for i in eval_idx if i != case_pos]
            if stem_idx:
                tot_c_nc += len(stem_idx)
                stem_matches = [p_cls[i] == g_cls[i] for i in stem_idx]
                cor_c_nc += sum(stem_matches)
                tot_w_nc += 1
                cor_w_nc += int(all(stem_matches))

    return dict(
        der=1.0 - cor_c / max(tot_c, 1),
        wer=1.0 - cor_w / max(tot_w, 1),
        der_no_case=1.0 - cor_c_nc / max(tot_c_nc, 1),
        wer_no_case=1.0 - cor_w_nc / max(tot_w_nc, 1),
        chars=tot_c,
        words=tot_w,
        chars_no_case=tot_c_nc,
        words_no_case=tot_w_nc,
    )


@torch.no_grad()
def eval_perplexity(
    model,
    tok,
    lines: Iterable[str],
    batch_size: int = 8,
    max_seq_len: int = 384,
) -> Dict[str, float]:
    """Measure next-token LM perplexity of `QwenFDA` on plain Arabic lines (`plain=True`)."""
    model.eval()
    device = next(model.parameters()).device
    pad_id = get_pad_id(tok)
    encoded = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        item = encode(tok, s, plain=True)
        if not item[0]:
            continue
        if len(item[0]) > max_seq_len:
            item = tuple(x[:max_seq_len] for x in item)
        if len(item[0]) >= 2:
            encoded.append(item)

    if not encoded:
        return {"ppl": float("nan"), "avg_nll": float("nan"), "tokens": 0}

    total_nll = 0.0
    total_toks = 0
    for i in range(0, len(encoded), batch_size):
        batch = collate(encoded[i : i + batch_size], pad_id)
        lm_labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        n_valid = int((lm_labels[:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        batch_dev["lm_labels"] = lm_labels.to(device)
        with _infer_autocast_ctx(model, device):
            out = model(**batch_dev, corrupt_p=0.0, drop_p=0.0, tok_drop_p=0.0, mode="causal")
        total_nll += float(out["lm_loss"].item()) * n_valid
        total_toks += n_valid

    avg_nll = total_nll / max(total_toks, 1)
    return {
        "ppl": math.exp(min(avg_nll, 20.0)),
        "avg_nll": avg_nll,
        "tokens": total_toks,
    }

