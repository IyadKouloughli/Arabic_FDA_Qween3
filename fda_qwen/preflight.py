"""Section 13 preflight checks (Checks 1-9 on test LM + real Qwen3-4B-Base verification)."""

import unicodedata
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import CHAR2ID, MAX_SLOTS, N_CLS, OTHER, TATWEEL, UNK_IN, is_mark
from .corruption import corrupt_inputs
from .factorize import (
    align_slots,
    collate,
    encode,
    factorize,
    get_pad_id,
    get_sep_id,
    rebuild_text,
)
from .inference import (
    _infer_autocast_ctx,
    _predict_token_slots,
    diacritize_bidirectional,
    diacritize_causal,
    diacritize_prefix,
    generate_diacritized,
)
from .metrics import compute_der_wer
from .model import QwenFDA


@torch.no_grad()
def check_real_model(model: QwenFDA, tok) -> None:
    """Verify Section 13 items 4 & 8 on the actual loaded Qwen/Qwen3-4B-Base model."""
    model.eval()
    device = next(model.parameters()).device
    emb_w = model.lm.get_input_embeddings().weight
    sep_id = get_sep_id(tok)
    sep_norm = emb_w[sep_id].float().norm().item()
    step = max(1, emb_w.size(0) // 4096)
    med_norm = emb_w[::step].float().norm(dim=-1).median().item()
    assert 0.1 * med_norm < sep_norm < 10.0 * med_norm, (
        f"Degenerate sep_id={sep_id} norm {sep_norm:.3f} vs vocab median {med_norm:.3f}"
    )

    batch = collate([encode(tok, "كَتَبَ الْوَلَدُ كِتَابًا، ١٢.", plain=False)], get_pad_id(tok))
    batch = {k: v.to(device) for k, v in batch.items()}
    assert model.fda(batch["diac_in"], batch["char_ids"]).abs().max().item() == 0.0
    lm_lab = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
    with _infer_autocast_ctx(model, device):
        out0 = model(**batch, lm_labels=lm_lab, corrupt_p=0.0, mode="causal")
        base_out = model.lm(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=lm_lab,
        )
    diff = abs(out0["lm_loss"].item() - base_out.loss.item())
    assert diff < 5e-2, f"Real-model step-0 lm_loss mismatch: {diff}"


def run_preflight_checks(
    tok=None,
    texts: Optional[Iterable[str]] = None,
    real_model: Optional[QwenFDA] = None,
) -> None:
    """Run Section 13 Checks 1-9 in fp32 on a small Qwen test config (plus real_model check)."""
    try:
        from transformers import Qwen3Config as _Cfg, Qwen3ForCausalLM as _LM
    except ImportError:
        from transformers import Qwen2Config as _Cfg, Qwen2ForCausalLM as _LM

    # Checks 1-3: Alignment, round-trip, mark coverage & split-UTF8 incremental sync
    if tok is not None:
        if texts is not None:
            sample_texts = []
            for idx_l, ln in enumerate(texts):
                if idx_l >= 10000:
                    break
                sample_texts.append(ln)
        else:
            sample_texts = [
                "كَتَبَ الْوَلَدُ كِتَابًا، ١٢.",
                "ضَرَبَ الرَّجُلُ هُدًى",
                "أَإِؤُئِةٌ وَلَدٌ يَكْتُبُ آىٱ",
            ]
        ar_total = ar_other = 0
        for line in sample_texts:
            if not line.strip():
                continue
            surf, cls = factorize(line)
            assert not any(is_mark(c) for c in surf)
            _, tchars = align_slots(tok, surf)
            owned = [c for tc in tchars for c in tc]
            assert len(owned) == len(set(owned))
            assert all(not surf[c].isspace() for c in owned)
            assert all(len(tc) <= MAX_SLOTS for tc in tchars)
            for idx_ch, ch in enumerate(surf):
                if CHAR2ID.get(ch, 1) >= 2:
                    ar_total += 1
                    if cls[idx_ch] == OTHER:
                        ar_other += 1
            if OTHER not in cls:
                rebuilt = rebuild_text(surf, cls)
                assert factorize(rebuilt) == (surf, cls)
                norm = unicodedata.normalize("NFC", line).replace(TATWEEL, "")
                assert sorted(rebuilt) == sorted(norm)
        assert ar_other / max(ar_total, 1) < 0.01, f"OTHER rate too high: {ar_other}/{ar_total}"

        split_surf, _ = factorize("ضَرَبَ")
        s_ids, s_tchars = align_slots(tok, split_surf)
        dec_prev, inc_chars = "", []
        for k in range(len(s_ids)):
            dec_cur = tok.decode(
                s_ids[: k + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False
            ).rstrip("\ufffd")
            inc_chars.append([c for c in dec_cur[len(dec_prev) :] if not c.isspace()])
            dec_prev = dec_cur
        assert [len(x) for x in inc_chars] == [len(x) for x in s_tchars]

    vocab_sz = len(tok) if tok is not None else 256
    cfg = _Cfg(
        vocab_size=vocab_sz,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        _attn_implementation="sdpa",
    )
    m = QwenFDA(lm=_LM(cfg), dtype=torch.float32, lm_chunk_size=4)
    m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if tok is not None:
        sample = "كَتَبَ الْوَلَدُ كِتَابًا، ١٢."
        plain = "كتب الولد كتابا، ١٢."
        d_item = encode(tok, sample, plain=False)
        p_item = encode(tok, plain, plain=True)
        assert [len(x) for x in d_item[1]] == [len(x) for x in p_item[1]]
        assert d_item[3] == p_item[3]
        assert all(all(v == UNK_IN for v in row) for row in p_item[1])
        assert all(all(v == -100 for v in row) for row in p_item[2])
        batch = collate([d_item, p_item], get_pad_id(tok))
    else:
        ids_a = torch.tensor([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 0]])
        attn_a = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]])
        diac_a = torch.zeros(2, 6, MAX_SLOTS, dtype=torch.long)
        char_a = torch.zeros(2, 6, MAX_SLOTS, dtype=torch.long)
        lab_a = torch.full((2, 6, MAX_SLOTS), -100, dtype=torch.long)
        for t_i in range(5):
            diac_a[0, t_i, :2] = torch.tensor([2 + (t_i % 5), 1])
            char_a[0, t_i, :2] = torch.tensor([10 + t_i, 20 + t_i])
            lab_a[0, t_i, :2] = torch.tensor([1 + (t_i % 5), 0])
        diac_a[0, 5, 0], char_a[0, 5, 0] = UNK_IN, 1
        diac_a[1, :5, 0], char_a[1, :5, 0] = UNK_IN, 10
        batch = dict(
            input_ids=ids_a,
            attention_mask=attn_a,
            diac_in=diac_a,
            char_ids=char_a,
            diac_labels=lab_a,
        )

    # Check 7: corrupt_inputs & tok_drop_p hygiene
    corr = corrupt_inputs(batch["diac_in"], batch["char_ids"], batch["diac_labels"], p=1.0)
    assert torch.equal(corr[1:], batch["diac_in"][1:])
    assert torch.equal(corr[batch["char_ids"] < 2], batch["diac_in"][batch["char_ids"] < 2])
    for ch in ("ا", "آ", "ى", "ٱ"):
        cid = CHAR2ID[ch]
        assert torch.equal(corr[batch["char_ids"] == cid], batch["diac_in"][batch["char_ids"] == cid])
    if tok is not None:
        wy_b = collate([encode(tok, "وَلَدٌ يَكْتُبُ", plain=False)], get_pad_id(tok))
        wy_c = corrupt_inputs(wy_b["diac_in"], wy_b["char_ids"], wy_b["diac_labels"], p=1.0)
        assert not torch.equal(wy_c, wy_b["diac_in"])

    seen_in = []
    hook = m.fda.register_forward_pre_hook(lambda mod, args: seen_in.append(args[0].detach().clone()))
    m.train()
    with torch.random.fork_rng():
        torch.manual_seed(0)
        out_tokdrop = m(**batch, corrupt_p=0.0, drop_p=0.0, tok_drop_p=0.5, mode="causal")
    hook.remove()
    lbl0 = batch["diac_labels"][0] >= 0
    seen0 = seen_in[0][0][lbl0]
    assert (seen0 == UNK_IN).any() and ((seen0 >= 1) & (seen0 <= N_CLS)).any()
    assert (batch["diac_labels"][0][lbl0] >= 0).all() and torch.isfinite(out_tokdrop["diac_loss"])

    # Check 4: Zero-start in fp32 & chunked LM loss + lm_head dtype cast
    m.eval()
    with torch.no_grad():
        lm_lab = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        out0 = m(**batch, lm_labels=lm_lab, corrupt_p=0.0, mode="causal")
        base_out = m.lm(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=lm_lab
        )
        assert abs(out0["lm_loss"].item() - base_out.loss.item()) < 1e-5
        x0 = m.lm.get_input_embeddings()(batch["input_ids"])
        lh0, _, _ = m._run_backbone(x0, attention_mask=batch["attention_mask"])
        ce_ref = F.cross_entropy(
            m.lm.lm_head(lh0[:, :-1]).reshape(-1, cfg.vocab_size).float(),
            lm_lab[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        assert abs(m._chunked_lm_loss(lh0, lm_lab).item() - ce_ref.item()) < 1e-5
        orig_head = m.lm.lm_head
        fp64_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(torch.float64)
        fp64_head.weight.copy_(orig_head.weight.detach().to(torch.float64))
        m.lm.lm_head = fp64_head
        try:
            assert torch.isfinite(m._chunked_lm_loss(lh0, lm_lab))
        finally:
            m.lm.lm_head = orig_head

    # Check 5: Freeze checks (Stage 1, Stage 2, Rule 1, & isolated quantized stub guard)
    m.train()
    m.freeze_base(True)
    m(**batch, corrupt_p=0.1, drop_p=0.1, tok_drop_p=0.2)["loss"].backward()
    assert all(p.grad is None for p in m.lm.parameters())
    assert m.fda.mlp[2].weight.grad is not None and m.fda.mlp[2].weight.grad.abs().sum() > 0
    assert m.layer_weights.grad is not None and m.slot.weight.grad is not None
    m.zero_grad(set_to_none=True)

    m.freeze_base(False)
    assert not m.lm.get_input_embeddings().weight.requires_grad
    assert not m.lm.get_output_embeddings().weight.requires_grad
    m(**batch, corrupt_p=0.1, tok_drop_p=0.2)["loss"].backward()
    assert m.lm.get_input_embeddings().weight.grad is None
    assert m.lm.get_output_embeddings().weight.grad is None
    m.zero_grad(set_to_none=True)

    class _StubQuantLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
            self.is_loaded_in_4bit = True
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 16)
            self.model.layers = nn.ModuleList([nn.Linear(16, 16)])
            self.lm_head = nn.Linear(16, 32, bias=False)
            self.q_w = nn.Parameter(torch.zeros(4, dtype=torch.uint8), requires_grad=False)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    q_m = QwenFDA(lm=_StubQuantLM(), dtype=torch.float32)
    try:
        q_m.freeze_base(False)
        raise AssertionError("Expected ValueError for quantized freeze_base(False) without PEFT")
    except ValueError:
        pass
    q_m.lm.peft_config = {"default": None}
    q_m.lm.lora_A = nn.Linear(4, 4, dtype=torch.float16)
    q_m.freeze_base(False)
    assert (
        q_m.lm.lora_A.weight.requires_grad
        and q_m.lm.lora_A.weight.dtype == torch.float32
        and not q_m.lm.model.layers[0].weight.requires_grad
    )

    # Randomize fda BEFORE Checks 6 & 8 so zero-init cannot mask leaks or KV mismatches
    with torch.no_grad():
        nn.init.normal_(m.fda.mlp[2].weight, std=0.02)
        nn.init.normal_(m.fda.mlp[2].bias, std=0.02)

    m.eval()
    with torch.no_grad():
        # Check 6: Non-trivial no-leakage (causal & bidirectional) + autocast + FA2 guard
        mod = {k: v.clone() for k, v in batch.items()}
        mod["diac_in"][:, 1] = torch.where(mod["diac_in"][:, 1] != 0, 5, 0)
        assert (
            m.fda(batch["diac_in"], batch["char_ids"]) - m.fda(mod["diac_in"], mod["char_ids"])
        ).abs().max() > 1e-4
        c_orig = m(**batch)["ctx"]
        c_mod = m(**mod)["ctx"]
        assert torch.allclose(c_orig[:, 1], c_mod[:, 1], atol=1e-6)
        assert not torch.allclose(c_orig[:, 2], c_mod[:, 2], atol=1e-6)
        assert torch.allclose(
            m(**batch, mode="bidirectional")["ctx"],
            m(**mod, mode="bidirectional")["ctx"],
            atol=1e-6,
        )
        dev_type = batch["input_ids"].device.type
        ac_dtype = torch.float16 if dev_type == "cuda" else torch.bfloat16
        with torch.amp.autocast(dev_type, dtype=ac_dtype):
            assert torch.isfinite(m(**batch, mode="bidirectional")["ctx"]).all()
        orig_attn = m.lm.config._attn_implementation
        m.lm.config._attn_implementation = "flash_attention_2"
        try:
            m(**batch, mode="bidirectional")
            raise AssertionError("Expected ValueError under flash_attention_2")
        except ValueError:
            pass
        finally:
            m.lm.config._attn_implementation = orig_attn

        # Check 8: KV equivalence (with non-zero fda), prefix, bidir, generate, DER/WER
        if tok is not None:
            txt = "كَتَبَ الْوَلَدُ كِتَابًا، ١٢."
            surf, _ = factorize(txt)
            pred_kv = diacritize_causal(m, tok, surf)
            b_pred = collate([encode(tok, pred_kv, plain=False)], get_pad_id(tok))
            ctx_full = m(**b_pred, corrupt_p=0.0, mode="causal")["ctx"]
            _, tchars = align_slots(tok, surf)
            out_cls_full = [0] * len(surf)
            for t, own in enumerate(tchars):
                if own:
                    row = [CHAR2ID.get(surf[c], 1) for c in own]
                    _, pm = _predict_token_slots(m, ctx_full[:, t], row, len(row))
                    for s, pr in pm.items():
                        out_cls_full[own[s]] = pr
            assert pred_kv == rebuild_text(surf, out_cls_full)
            assert diacritize_prefix(m, tok, surf)
            assert diacritize_bidirectional(m, tok, surf)
            gen = generate_diacritized(m, tok, "كتب ", max_new_tokens=4, temperature=0.8, top_p=0.9)
            assert isinstance(gen, str) and len(gen) >= len("كتب ")
            m_ex = compute_der_wer([(txt, txt)])
            m_nc = compute_der_wer([("كِتَابًا", "كِتَابَا"), ("هُدًى", "هُدَى")])
            assert m_ex["der"] == 0.0 and m_nc["der"] > 0.0 and m_nc["der_no_case"] == 0.0

    if real_model is not None:
        check_real_model(real_model, tok)

