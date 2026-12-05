"""FDAEmbedding, QwenFDA model, precision helpers, and lightweight checkpoint I/O."""

import json
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .constants import MAX_SLOTS, N_CHARS, N_CLS, N_IN, UNK_IN
from .corruption import CORRUPT_TABLE, corrupt_inputs


def _autocast_enabled(dev: str) -> bool:
    """Return True if autocast is active on `dev`, supporting PyTorch < 2.4 and >= 2.4."""
    if hasattr(torch, "get_autocast_dtype"):
        return torch.is_autocast_enabled(dev)
    if dev == "cuda":
        return torch.is_autocast_enabled()
    return dev == "cpu" and torch.is_autocast_cpu_enabled()


def _active_compute_dtype(t: torch.Tensor) -> torch.dtype:
    """Return active autocast dtype for tensor `t`'s device, or `t.dtype` when disabled."""
    dev = t.device.type
    if not _autocast_enabled(dev):
        return t.dtype
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype(dev)
    return torch.get_autocast_gpu_dtype() if dev == "cuda" else torch.get_autocast_cpu_dtype()


class FDAEmbedding(nn.Module):
    """Input-side factorized diacritic, slot-offset, and Arabic character embedding MLP."""

    def __init__(self, d: int, n_in: int = N_IN, n_chars: int = N_CHARS, slots: int = MAX_SLOTS):
        super().__init__()
        self.diac = nn.Embedding(n_in, d, padding_idx=0)
        self.pos = nn.Embedding(slots, d)
        self.char = nn.Embedding(n_chars, d, padding_idx=0)
        for e in (self.diac, self.pos, self.char):
            nn.init.normal_(e.weight, std=0.02)
        with torch.no_grad():
            self.diac.weight[0].zero_()
            self.char.weight[0].zero_()
        self.mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, diac_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        B, L, _ = diac_ids.shape
        b, t, s = (diac_ids != 0).nonzero(as_tuple=True)
        if b.numel() == 0:
            return self.mlp[2].weight.new_zeros(B, L, self.mlp[2].out_features, dtype=torch.float32)
        with torch.amp.autocast(device_type=diac_ids.device.type, enabled=False):
            e = torch.cat(
                [self.diac(diac_ids[b, t, s]), self.pos(s), self.char(char_ids[b, t, s])],
                dim=-1,
            )
            h = self.mlp(e.float())
            out = h.new_zeros(B * L, h.shape[-1], dtype=torch.float32)
            out.index_add_(0, b * L + t, h)
        return out.view(B, L, -1)


class QwenFDA(nn.Module):
    """Factorized Diacritics Architecture wrapped around Qwen3-4B (or Qwen test LMs)."""

    def __init__(
        self,
        name: str = "Qwen/Qwen3-4B",
        diac_weight: float = 1.0,
        dtype: torch.dtype = torch.bfloat16,
        load_in_4bit: bool = False,
        attn_implementation: str = "sdpa",
        lm_chunk_size: int = 512,
        device_map: Optional[Any] = None,
        lm: Optional[nn.Module] = None,
    ):
        super().__init__()
        if lm is None:
            import transformers

            ver = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
            dtype_key = "dtype" if ver >= (4, 56) else "torch_dtype"
            load_kwargs: Dict[str, Any] = {
                "attn_implementation": attn_implementation,
                dtype_key: dtype,
            }
            if load_in_4bit:
                if device_map is None:
                    device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else "auto"
                load_kwargs["device_map"] = device_map
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
            elif device_map is not None:
                load_kwargs["device_map"] = device_map
            self.lm = transformers.AutoModelForCausalLM.from_pretrained(name, **load_kwargs)
        else:
            self.lm = lm

        d = self.lm.config.hidden_size
        _, layers, _ = self._lm_parts()
        n_layers = len(layers)
        self.tap_indices = sorted({max(0, n_layers // 3 - 1), max(0, (2 * n_layers) // 3 - 1)})
        self.layer_weights = nn.Parameter(torch.zeros(len(self.tap_indices) + 1))
        self.fda = FDAEmbedding(d)
        self.slot = nn.Embedding(MAX_SLOTS, d)
        nn.init.normal_(self.slot.weight, std=0.02)
        self.head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, N_CLS),
        )
        self.register_buffer("corrupt_table", CORRUPT_TABLE.clone(), persistent=False)
        self.diac_weight = diac_weight
        self.lm_chunk_size = lm_chunk_size

        lm_dev = next((p.device for p in self.lm.parameters() if p.device.type != "meta"), None)
        if lm_dev is not None and lm_dev.type != "cpu":
            self.layer_weights = nn.Parameter(self.layer_weights.detach().to(lm_dev))
            self.fda.to(lm_dev)
            self.slot.to(lm_dev)
            self.head.to(lm_dev)
            self.corrupt_table = self.corrupt_table.to(lm_dev)

    def _lm_parts(self):
        base = self.lm.get_base_model() if hasattr(self.lm, "get_base_model") else self.lm
        backbone = getattr(base, "model", None) or getattr(base, "transformer")
        layers = getattr(backbone, "layers", None) or getattr(backbone, "h")
        lm_head = self.lm.get_output_embeddings() or getattr(base, "lm_head")
        return backbone, layers, lm_head

    def freeze_base(self, freeze: bool = True) -> None:
        """Freeze base LM (Stage 1) or unfreeze trainable blocks / LoRA adapters (Stage 2)."""
        is_peft = hasattr(self.lm, "peft_config")
        is_quant = bool(
            getattr(self.lm, "is_loaded_in_4bit", False)
            or getattr(self.lm, "is_loaded_in_8bit", False)
        )
        if not freeze and not is_peft and (
            is_quant or any(not p.is_floating_point() for p in self.lm.parameters())
        ):
            raise ValueError(
                "Cannot unfreeze a 4-bit/8-bit quantized base model without PEFT LoRA; "
                "attach LoRA with get_peft_model(...) before calling freeze_base(False)."
            )
        for param_name, p in self.lm.named_parameters():
            if freeze:
                p.requires_grad = False
            elif is_peft:
                # Stage 2 with LoRA/QLoRA: keep base/4-bit weights frozen, train only float32 adapters
                is_lora = "lora_" in param_name
                if is_lora and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad = is_lora
            else:
                p.requires_grad = True
        # Rule 1: token embeddings and lm_head stay frozen in every stage
        emb = self.lm.get_input_embeddings()
        if emb is not None:
            for p in emb.parameters():
                p.requires_grad = False
        head = self.lm.get_output_embeddings()
        if head is not None:
            for p in head.parameters():
                p.requires_grad = False
        if not freeze and getattr(self.lm, "is_gradient_checkpointing", False):
            if hasattr(self.lm, "enable_input_require_grads"):
                self.lm.enable_input_require_grads()

    def _tok_feat(self, emb: torch.Tensor) -> torch.Tensor:
        """Normalize frozen token embeddings to unit scale matching h_feat."""
        with torch.amp.autocast(device_type=emb.device.type, enabled=False):
            return F.layer_norm(emb.float(), (emb.shape[-1],))

    def head_logits(
        self, ctx: torch.Tensor, slot_idx: torch.Tensor, char_idx: torch.Tensor
    ) -> torch.Tensor:
        """Compute 17-class diacritic logits in float32 with balanced unit-scale inputs."""
        d = ctx.shape[-1]
        with torch.amp.autocast(device_type=ctx.device.type, enabled=False):
            z = (
                ctx.float()
                + F.layer_norm(self.slot(slot_idx).float(), (d,))
                + F.layer_norm(self.fda.char(char_idx).float(), (d,))
            )
            return self.head(z)

    def _run_backbone(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
    ):
        backbone, layers, _ = self._lm_parts()
        if use_cache and past_key_values is None:
            try:
                from transformers.cache_utils import DynamicCache

                past_key_values = DynamicCache()
            except Exception:
                past_key_values = None
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for idx in self.tap_indices:
            def _make_hook(i: int):
                def _hook(mod, inp, out):
                    captured[i] = out[0] if isinstance(out, tuple) else out

                return _hook

            handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
        try:
            bb_out = backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            feats = [captured[i] for i in self.tap_indices] + [bb_out.last_hidden_state]
        finally:
            for h in handles:
                h.remove()
            captured.clear()
        d = feats[0].size(-1)
        with torch.amp.autocast(device_type=inputs_embeds.device.type, enabled=False):
            w = F.softmax(self.layer_weights.float(), dim=0)
            h_feat = sum(wi * F.layer_norm(fi.float(), (d,)) for wi, fi in zip(w, feats))
        return bb_out.last_hidden_state, h_feat, bb_out.past_key_values

    def _chunked_lm_loss(self, last_hidden: torch.Tensor, lm_labels: torch.Tensor) -> torch.Tensor:
        _, _, lm_head = self._lm_parts()
        lm_dtype = next((p.dtype for p in lm_head.parameters()), last_hidden.dtype)
        shift_h = last_hidden[:, :-1, :].reshape(-1, last_hidden.size(-1))
        shift_y = lm_labels[:, 1:].reshape(-1)
        keep = shift_y != -100
        shift_h, shift_y = shift_h[keep], shift_y[keep]
        n_valid = shift_y.numel()
        if n_valid == 0:
            return (last_hidden.sum() * 0.0).float()
        total = last_hidden.new_zeros((), dtype=torch.float32)
        need_ckpt = torch.is_grad_enabled() and (
            shift_h.requires_grad or any(p.requires_grad for p in lm_head.parameters())
        )

        def _chunk_ce(h_part: torch.Tensor, y_part: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(lm_head(h_part.to(lm_dtype)).float(), y_part, reduction="sum")

        for i in range(0, n_valid, self.lm_chunk_size):
            hc, yc = shift_h[i : i + self.lm_chunk_size], shift_y[i : i + self.lm_chunk_size]
            if need_ckpt:
                total = total + checkpoint(_chunk_ce, hc, yc, use_reentrant=False)
            else:
                total = total + _chunk_ce(hc, yc)
        return total / n_valid

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        diac_in: torch.Tensor,
        char_ids: torch.Tensor,
        diac_labels: Optional[torch.Tensor] = None,
        lm_labels: Optional[torch.Tensor] = None,
        corrupt_p: float = 0.0,
        drop_p: float = 0.0,
        tok_drop_p: float = 0.0,
        mode: str = "causal",
    ) -> Dict[str, Any]:
        B, L = input_ids.shape
        assert L > 0, "Sequence length L must be > 0 (filter blank lines before collate)."
        assert diac_in.shape == (B, L, MAX_SLOTS) and char_ids.shape == (B, L, MAX_SLOTS)
        emb = self.lm.get_input_embeddings()(input_ids)

        if mode == "bidirectional":
            attn_impl = getattr(self.lm.config, "_attn_implementation", "sdpa")
            if attn_impl == "flash_attention_2":
                raise ValueError("mode='bidirectional' requires attn_implementation='sdpa' or 'eager'.")
            diac_in = torch.where(diac_in != 0, UNK_IN, 0)
            x = emb + self.fda(diac_in, char_ids).to(emb.dtype)
            qcfg = getattr(getattr(self.lm.config, "quantization_config", None), "bnb_4bit_compute_dtype", None)
            if (
                not _autocast_enabled(emb.device.type)
                and emb.device.type == "cuda"
                and isinstance(qcfg, torch.dtype)
            ):
                mask_dtype = qcfg
            else:
                mask_dtype = _active_compute_dtype(emb)
            min_val = torch.finfo(mask_dtype).min
            attn_bool = attention_mask.bool()
            mask_4d = torch.where(attn_bool[:, None, None, :], 0.0, min_val).to(mask_dtype)
            mask_4d = mask_4d.expand(B, 1, L, L)
            _, h_feat, _ = self._run_backbone(x, attention_mask=mask_4d, use_cache=False)
            ctx = h_feat + self._tok_feat(emb)
            lm_loss = None
        elif mode == "causal":
            if self.training:
                if corrupt_p > 0 and diac_labels is not None:
                    diac_in = corrupt_inputs(diac_in, char_ids, diac_labels, corrupt_p, self.corrupt_table)
                if drop_p > 0:
                    keep_seq = torch.rand(B, 1, 1, device=diac_in.device) >= drop_p
                    diac_in = torch.where((diac_in != 0) & (~keep_seq), UNK_IN, diac_in)
                if tok_drop_p > 0 and diac_labels is not None:
                    has_label = ((diac_labels != -100) & (char_ids >= 2)).any(dim=-1, keepdim=True)
                    drop_tok = (torch.rand(B, L, 1, device=diac_in.device) < tok_drop_p) & has_label
                    diac_in = torch.where((diac_in != 0) & drop_tok, UNK_IN, diac_in)
            x = emb + self.fda(diac_in, char_ids).to(emb.dtype)
            last_hidden, h_feat, _ = self._run_backbone(x, attention_mask=attention_mask, use_cache=False)
            ctx = F.pad(h_feat[:, :-1], (0, 0, 1, 0)) + self._tok_feat(emb)
            if lm_labels is None:
                lm_labels = input_ids.masked_fill(attention_mask == 0, -100)
            lm_loss = self._chunked_lm_loss(last_hidden, lm_labels)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        assert ctx.shape == emb.shape
        loss, diac_loss, logits = lm_loss, None, None
        if diac_labels is not None:
            b, t, s = ((diac_labels != -100) & (char_ids >= 2)).nonzero(as_tuple=True)
            if b.numel() > 0:
                logits = self.head_logits(ctx[b, t], s, char_ids[b, t, s])
                diac_loss = F.cross_entropy(logits.float(), diac_labels[b, t, s])
                loss = diac_loss if lm_loss is None else lm_loss + self.diac_weight * diac_loss
            elif loss is None:
                loss = (ctx.sum() * 0.0).float()

        return dict(loss=loss, lm_loss=lm_loss, diac_loss=diac_loss, diac_logits=logits, ctx=ctx)


def save_fda_checkpoint(
    model: QwenFDA,
    ckpt_dir: str,
    meta: Optional[Dict[str, Any]] = None,
    trainer_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Save trainable FDA modules (~133 MB), optional trainer state, and optional PEFT adapter."""
    os.makedirs(ckpt_dir, exist_ok=True)
    fda_payload = {
        "fda": {k: v.detach().cpu().float() for k, v in model.fda.state_dict().items()},
        "slot": {k: v.detach().cpu().float() for k, v in model.slot.state_dict().items()},
        "head": {k: v.detach().cpu().float() for k, v in model.head.state_dict().items()},
        "layer_weights": model.layer_weights.detach().cpu().float(),
        "meta": meta or {},
    }
    torch.save(fda_payload, os.path.join(ckpt_dir, "fda_weights.pt"))
    if meta is not None:
        with open(os.path.join(ckpt_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    if trainer_state is not None:
        torch.save(trainer_state, os.path.join(ckpt_dir, "trainer_state.pt"))
    if hasattr(model.lm, "peft_config"):
        adapter_dir = os.path.join(ckpt_dir, "lora_adapter")
        model.lm.save_pretrained(adapter_dir)


def load_fda_checkpoint(
    model: QwenFDA,
    ckpt_dir: str,
    is_trainable: bool = False,
) -> Dict[str, Any]:
    """Restore trainable FDA modules (and optional PEFT LoRA adapter) from `ckpt_dir`."""
    fda_path = os.path.join(ckpt_dir, "fda_weights.pt")
    payload = torch.load(fda_path, map_location="cpu")
    dev = model.layer_weights.device
    model.fda.load_state_dict({k: v.to(dev) for k, v in payload["fda"].items()})
    model.slot.load_state_dict({k: v.to(dev) for k, v in payload["slot"].items()})
    model.head.load_state_dict({k: v.to(dev) for k, v in payload["head"].items()})
    with torch.no_grad():
        model.layer_weights.data.copy_(payload["layer_weights"].to(dev))

    adapter_dir = os.path.join(ckpt_dir, "lora_adapter")
    if os.path.isdir(adapter_dir):
        if hasattr(model.lm, "peft_config") and hasattr(model.lm, "load_adapter"):
            model.lm.load_adapter(adapter_dir, adapter_name="default", is_trainable=is_trainable)
            if hasattr(model.lm, "set_adapter"):
                model.lm.set_adapter("default")
        else:
            from peft import PeftModel

            model.lm = PeftModel.from_pretrained(model.lm, adapter_dir, is_trainable=is_trainable)
    if is_trainable and hasattr(model.lm, "peft_config"):
        model.freeze_base(False)
    return payload.get("meta", {})

