"""Two-stage trainer for FDA on Qwen3-4B-Base (T4 4-bit QLoRA fp16 or L4/A100 bf16 LoRA)."""

import argparse
import json
import math
import os
import time
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, Subset

from _common import (
    build_offline_tiny_qwen,
    configure_utf8_stdio,
    parse_dtype,
    resolve_path,
)
from fda_qwen import (
    ByteOffsetCorpus,
    FDACollator,
    MixedArabicDataset,
    QwenFDA,
    check_real_model,
    compute_der_wer,
    diacritize_long_text,
    load_fda_checkpoint,
    run_preflight_checks,
    save_fda_checkpoint,
)
from fda_qwen.inference import _infer_autocast_ctx


def _make_grad_scaler():
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _cosine_lr_lambda(warmup_steps: int, total_steps: int):
    def _fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return _fn


@torch.no_grad()
def evaluate_validation(
    model: QwenFDA,
    tok,
    val_lines,
    pad_id: int,
    max_seq_len: int,
    max_val_lines: int,
    mode: str = "causal",
) -> Dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    collator = FDACollator(tok, max_seq_len=max_seq_len)
    subset = [ln for ln in val_lines[:max_val_lines] if ln.strip()]
    if not subset:
        return {}

    tot_loss = tot_lm = tot_diac = 0.0
    n_batches = 0
    for i in range(0, len(subset), 4):
        batch = collator([(s, False) for s in subset[i : i + 4]])
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        with _infer_autocast_ctx(model, device):
            out = model(**batch_dev, corrupt_p=0.0, drop_p=0.0, tok_drop_p=0.0, mode=mode)
        tot_loss += float(out["loss"].item())
        if out["lm_loss"] is not None:
            tot_lm += float(out["lm_loss"].item())
        if out["diac_loss"] is not None:
            tot_diac += float(out["diac_loss"].item())
        n_batches += 1

    der_sample = subset[: min(len(subset), 40)]
    pairs = [
        (gold, diacritize_long_text(model, tok, gold, mode=mode, max_chunk_tokens=max_seq_len))
        for gold in der_sample
    ]
    dw = compute_der_wer(pairs)
    return {
        "val_loss": tot_loss / max(n_batches, 1),
        "val_lm_loss": tot_lm / max(n_batches, 1),
        "val_diac_loss": tot_diac / max(n_batches, 1),
        **{f"val_{k}": v for k, v in dw.items()},
    }


def _resolve_best_der(
    ckpt_root: str,
    stage_name: str,
    resume_tstate: Optional[Dict[str, Any]],
) -> float:
    """Restore best validation DER from trainer state or existing `{stage}_best/meta.json`."""
    best_der = float("inf")
    if resume_tstate is not None and resume_tstate.get("best_der") is not None:
        best_der = min(best_der, float(resume_tstate["best_der"]))
    best_meta_path = os.path.join(ckpt_root, f"{stage_name}_best", "meta.json")
    if os.path.isfile(best_meta_path):
        try:
            with open(best_meta_path, "r", encoding="utf-8") as mf:
                meta_der = json.load(mf).get("val_der")
            if meta_der is not None:
                best_der = min(best_der, float(meta_der))
        except (OSError, ValueError, TypeError):
            pass
    return best_der


def _resolve_resume_dir(args, out_dir: str) -> Optional[str]:
    """Select checkpoint directory: honor explicit `--resume`, or auto-pick latest stage checkpoint."""
    explicit = resolve_path(args.resume) if args.resume else None
    if not args.auto_resume:
        return explicit

    def _has_ckpt(name: str) -> Optional[str]:
        cand = os.path.join(out_dir, name)
        return cand if os.path.isfile(os.path.join(cand, "fda_weights.pt")) else None

    if args.stage == "stage1":
        return _has_ckpt("stage1_latest") or explicit
    if args.stage == "stage2":
        return _has_ckpt("stage2_latest") or explicit or _has_ckpt("stage1_best")
    return _has_ckpt("stage2_latest") or _has_ckpt("stage1_latest") or explicit


def _run_stage(
    stage_name: str,
    model: QwenFDA,
    tok,
    train_ds: MixedArabicDataset,
    collator: FDACollator,
    val_lines,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: Optional[Any],
    ac_dtype: Optional[torch.dtype],
    args,
    stage_steps: int,
    log_path: str,
    ckpt_root: str,
    start_step: int = 0,
    start_epoch: int = 0,
    start_batches_done: Optional[int] = None,
    best_der: float = float("inf"),
    bidir_ratio: float = 0.0,
) -> None:
    if start_step >= stage_steps:
        print(f"[{stage_name}] Already at step {start_step}/{stage_steps}; skipping.")
        return
    device = next(model.parameters()).device
    pad_id = collator.pad_id
    step = start_step
    epoch = start_epoch
    skip_batches = start_batches_done
    accum_count = 0
    window_steps = 0
    running_loss = 0.0
    running_lm = 0.0
    running_diac = 0.0
    running_toks = 0
    t_stage_start = time.time()
    t_window_start = t_stage_start

    optimizer.zero_grad(set_to_none=True)
    model.train()

    while step < stage_steps:
        train_ds.set_epoch(epoch)
        n_items = len(train_ds)
        total_batches = math.ceil(n_items / args.batch_size)
        if skip_batches is None:
            # Backward-compatible fallback for older checkpoints without `batches_done`
            skip_batches = max(0, step * args.grad_accum - epoch * total_batches)
        start_batch = skip_batches
        skip_batches = 0
        if start_batch >= total_batches:
            skip_batches = start_batch - total_batches
            epoch += 1
            continue
        start_item = start_batch * args.batch_size
        epoch_ds = train_ds if start_item == 0 else Subset(train_ds, range(start_item, n_items))
        loader = DataLoader(
            epoch_ds,
            batch_size=args.batch_size,
            shuffle=False,  # Epoch shuffling + micro-batch diacritic quota handled inside MixedArabicDataset
            num_workers=args.num_workers,
            collate_fn=collator,
            drop_last=False,
        )
        for batch_offset, batch in enumerate(loader):
            if step >= stage_steps:
                break
            batch_dev = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch.items()}
            mode = "causal"
            if bidir_ratio > 0.0 and ((step * args.grad_accum + accum_count) % 10) < int(round(10 * bidir_ratio)):
                # Only switch batch to bidirectional if it contains labeled diacritics
                if (batch_dev["diac_labels"] != -100).any():
                    mode = "bidirectional"

            if ac_dtype is not None and device.type == "cuda":
                ac_ctx = torch.amp.autocast("cuda", dtype=ac_dtype)
            else:
                ac_ctx = torch.amp.autocast("cpu", enabled=False)

            with ac_ctx:
                out = model(
                    **batch_dev,
                    corrupt_p=args.corrupt_p if mode == "causal" else 0.0,
                    drop_p=args.drop_p if mode == "causal" else 0.0,
                    tok_drop_p=args.tok_drop_p if mode == "causal" else 0.0,
                    mode=mode,
                )
                loss = out["loss"] / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(out["loss"].item())
            if out["lm_loss"] is not None:
                running_lm += float(out["lm_loss"].item())
            if out["diac_loss"] is not None:
                running_diac += float(out["diac_loss"].item())
            running_toks += int(batch_dev["attention_mask"].sum().item())
            accum_count += 1

            if accum_count < args.grad_accum:
                continue

            if scaler is not None:
                scaler.unscale_(optimizer)
            trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            step += 1
            window_steps += 1
            accum_count = 0

            if step == 100 or step % args.log_every == 0 or step == stage_steps:
                now = time.time()
                dt_win = max(now - t_window_start, 1e-6)
                dt_tot = max(now - t_stage_start, 1e-6)
                toks_sec = running_toks / dt_win
                denom = args.grad_accum * max(window_steps, 1)
                rec = {
                    "stage": stage_name,
                    "step": step,
                    "epoch": epoch,
                    "loss": running_loss / denom,
                    "lm_loss": running_lm / denom,
                    "diac_loss": running_diac / denom,
                    "toks_per_sec": round(toks_sec, 1),
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_sec": round(dt_tot, 1),
                }
                if scaler is not None:
                    rec["grad_scale"] = scaler.get_scale()
                print(
                    f"[{stage_name}] step={step}/{stage_steps} "
                    f"loss={rec['loss']:.4f} lm={rec['lm_loss']:.4f} diac={rec['diac_loss']:.4f} "
                    f"tok/s={rec['toks_per_sec']:.1f} lr={rec['lr']:.2e}"
                )
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                running_loss = running_lm = running_diac = 0.0
                running_toks = 0
                window_steps = 0
                t_window_start = now

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == stage_steps) and val_lines:
                val_metrics = evaluate_validation(
                    model, tok, val_lines, pad_id, args.max_seq_len, args.max_val_lines, mode="causal"
                )
                model.train()
                val_metrics.update({"stage": stage_name, "step": step, "event": "val"})
                print(
                    f"[{stage_name} VAL step={step}] val_loss={val_metrics.get('val_loss', 0):.4f} "
                    f"DER={val_metrics.get('val_der', 0)*100:.2f}% "
                    f"DER-NC={val_metrics.get('val_der_no_case', 0)*100:.2f}% "
                    f"WER={val_metrics.get('val_wer', 0)*100:.2f}%"
                )
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(val_metrics) + "\n")
                cur_der = val_metrics.get("val_der", float("inf"))
                if cur_der < best_der:
                    best_der = cur_der
                    save_fda_checkpoint(
                        model,
                        os.path.join(ckpt_root, f"{stage_name}_best"),
                        meta={"stage": stage_name, "step": step, "val_der": best_der},
                    )

            if args.save_every > 0 and (step % args.save_every == 0 or step == stage_steps):
                batches_done = start_batch + batch_offset + 1
                save_epoch = epoch + 1 if batches_done >= total_batches else epoch
                save_batches_done = 0 if batches_done >= total_batches else batches_done
                t_state = {
                    "step": step,
                    "epoch": save_epoch,
                    "batches_done": save_batches_done,
                    "best_der": best_der,
                    "torch_rng": torch.random.get_rng_state(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                }
                save_fda_checkpoint(
                    model,
                    os.path.join(ckpt_root, f"{stage_name}_latest"),
                    meta={"stage": stage_name, "step": step, "best_der": best_der},
                    trainer_state=t_state,
                )
        epoch += 1


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Train QwenFDA on T4 QLoRA or L4/A100 bf16.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-4B")
    parser.add_argument("--offline_tiny", action="store_true")
    parser.add_argument("--stage", choices=["stage1", "stage2", "both"], default="both")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", default="auto", help="auto -> fp16 for 4bit, bf16 for CUDA non-4bit, fp32 CPU.")
    parser.add_argument("--attn_implementation", default="sdpa")
    parser.add_argument("--lm_chunk_size", type=int, default=256)
    parser.add_argument("--diac_weight", type=float, default=1.0)

    parser.add_argument("--diac_train", default="data/train_diac.txt")
    parser.add_argument("--diac_val", default="data/val_diac.txt")
    parser.add_argument("--plain_train", default="data/train_plain.txt")
    parser.add_argument("--plain_ratio", type=float, default=0.30)
    parser.add_argument("--max_train_lines", type=int, default=None)
    parser.add_argument("--max_plain_lines", type=int, default=None)
    parser.add_argument("--max_val_lines", type=int, default=300)
    parser.add_argument("--max_seq_len", type=int, default=384)
    parser.add_argument("--max_words", type=int, default=140)
    parser.add_argument("--prefix_mode", action="store_true")
    parser.add_argument("--optional_bidir_ratio", type=float, default=0.0)

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--stage1_steps", type=int, default=2000)
    parser.add_argument("--stage2_steps", type=int, default=2000)
    parser.add_argument("--warmup_frac", type=float, default=0.03)
    parser.add_argument("--lr_stage1", type=float, default=1e-3)
    parser.add_argument("--lr_lora", type=float, default=1e-4)
    parser.add_argument("--lr_stage2_fda", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--corrupt_p", type=float, default=0.1)
    parser.add_argument("--drop_p", type=float, default=0.1)
    parser.add_argument("--tok_drop_p", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output_dir", default="checkpoints/qwen3_fda")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--auto_resume",
        action="store_true",
        help="Auto-resume from {output_dir}/{stage}_latest if present before falling back to --resume.",
    )
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--skip_preflight", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.jsonl")

    has_cuda = torch.cuda.is_available()
    if args.dtype == "auto":
        if args.offline_tiny or not has_cuda:
            dt = torch.float32
        elif args.load_in_4bit:
            dt = torch.float16
        else:
            dt = torch.bfloat16
    else:
        dt = parse_dtype(args.dtype)

    ac_dtype: Optional[torch.dtype] = dt if (has_cuda and dt in (torch.float16, torch.bfloat16)) else None

    if args.offline_tiny:
        tok, base_lm = build_offline_tiny_qwen()
        if not args.skip_preflight:
            run_preflight_checks(tok)
        model = QwenFDA(lm=base_lm, diac_weight=args.diac_weight, dtype=dt, lm_chunk_size=min(args.lm_chunk_size, 32))
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
        if not args.skip_preflight:
            run_preflight_checks(tok)
        model = QwenFDA(
            name=args.model_name,
            diac_weight=args.diac_weight,
            dtype=dt,
            load_in_4bit=args.load_in_4bit,
            attn_implementation=args.attn_implementation,
            lm_chunk_size=args.lm_chunk_size,
        )
        if not args.load_in_4bit and has_cuda:
            model = model.cuda()
        if not args.skip_preflight:
            check_real_model(model, tok)

        if args.load_in_4bit:
            from peft import prepare_model_for_kbit_training

            model.lm = prepare_model_for_kbit_training(model.lm, use_gradient_checkpointing=True)
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.lm, "enable_input_require_grads"):
            model.lm.enable_input_require_grads()

    diac_corpus = ByteOffsetCorpus(resolve_path(args.diac_train), max_lines=args.max_train_lines)
    plain_path = resolve_path(args.plain_train) if args.plain_train else ""
    plain_corpus = (
        ByteOffsetCorpus(plain_path, max_lines=args.max_plain_lines)
        if (plain_path and os.path.isfile(plain_path) and args.plain_ratio > 0.0)
        else None
    )
    train_ds = MixedArabicDataset(
        diac_corpus,
        plain_corpus=plain_corpus,
        plain_ratio=args.plain_ratio,
        batch_size=args.batch_size,
        seed=args.seed,
        max_words=args.max_words,
    )
    collator = FDACollator(tok, max_seq_len=args.max_seq_len, prefix_mode=args.prefix_mode)

    val_lines = []
    val_path = resolve_path(args.diac_val) if args.diac_val else ""
    if val_path and os.path.isfile(val_path):
        with open(val_path, "r", encoding="utf-8") as vf:
            for ln in vf:
                if ln.strip():
                    val_lines.append(ln.strip())
                    if args.max_val_lines and len(val_lines) >= args.max_val_lines:
                        break

    scaler = _make_grad_scaler() if (has_cuda and ac_dtype == torch.float16) else None

    resume_meta = {}
    resume_tstate = None
    resume_dir = _resolve_resume_dir(args, out_dir)
    if resume_dir:
        resume_meta = load_fda_checkpoint(model, resume_dir, is_trainable=(args.stage in ("stage2", "both")))
        tstate_path = os.path.join(resume_dir, "trainer_state.pt")
        if os.path.isfile(tstate_path):
            resume_tstate = torch.load(tstate_path, map_location="cpu")
        print(f"[Resume] Loaded checkpoint from {resume_dir} (meta={resume_meta})")

    if args.stage == "stage1" or (args.stage == "both" and resume_meta.get("stage") != "stage2"):
        model.freeze_base(True)
        params1 = [p for p in model.parameters() if p.requires_grad]
        opt1 = torch.optim.AdamW(params1, lr=args.lr_stage1, weight_decay=args.weight_decay)
        sched1 = torch.optim.lr_scheduler.LambdaLR(
            opt1, _cosine_lr_lambda(int(args.stage1_steps * args.warmup_frac), args.stage1_steps)
        )
        s1_step = s1_epoch = 0
        s1_batches_done: Optional[int] = 0
        s1_tstate = resume_tstate if (resume_tstate is not None and resume_meta.get("stage") == "stage1") else None
        if s1_tstate is not None:
            opt1.load_state_dict(s1_tstate["optimizer"])
            sched1.load_state_dict(s1_tstate["scheduler"])
            if scaler is not None and s1_tstate.get("scaler"):
                scaler.load_state_dict(s1_tstate["scaler"])
            if s1_tstate.get("torch_rng") is not None:
                try:
                    torch.random.set_rng_state(s1_tstate["torch_rng"])
                except RuntimeError:
                    pass
            s1_step = int(s1_tstate.get("step", 0))
            s1_epoch = int(s1_tstate.get("epoch", 0))
            s1_batches_done = s1_tstate.get("batches_done")
        s1_best_der = _resolve_best_der(out_dir, "stage1", s1_tstate)
        _run_stage(
            "stage1",
            model,
            tok,
            train_ds,
            collator,
            val_lines,
            opt1,
            sched1,
            scaler,
            ac_dtype,
            args,
            args.stage1_steps,
            log_path,
            out_dir,
            start_step=s1_step,
            start_epoch=s1_epoch,
            start_batches_done=s1_batches_done,
            best_der=s1_best_der,
        )

    if args.stage in ("stage2", "both"):
        if not hasattr(model.lm, "peft_config") and not args.offline_tiny:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model.lm = get_peft_model(model.lm, lora_cfg)
        model.freeze_base(False)
        assert not model.lm.get_input_embeddings().weight.requires_grad
        assert not model.lm.get_output_embeddings().weight.requires_grad
        if scaler is not None:
            assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

        lora_params = [p for n, p in model.lm.named_parameters() if p.requires_grad and "lora_" in n]
        fda_params = (
            list(model.fda.parameters())
            + list(model.slot.parameters())
            + list(model.head.parameters())
            + [model.layer_weights]
        )
        other_lm_params = [p for n, p in model.lm.named_parameters() if p.requires_grad and "lora_" not in n]
        param_groups = [{"params": fda_params, "lr": args.lr_stage2_fda}]
        if lora_params or other_lm_params:
            param_groups.insert(0, {"params": lora_params + other_lm_params, "lr": args.lr_lora})

        opt2 = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        sched2 = torch.optim.lr_scheduler.LambdaLR(
            opt2, _cosine_lr_lambda(int(args.stage2_steps * args.warmup_frac), args.stage2_steps)
        )
        scaler2 = _make_grad_scaler() if (has_cuda and ac_dtype == torch.float16) else None
        s2_step = s2_epoch = 0
        s2_batches_done: Optional[int] = 0
        s2_tstate = resume_tstate if (resume_tstate is not None and resume_meta.get("stage") == "stage2") else None
        if s2_tstate is not None:
            opt2.load_state_dict(s2_tstate["optimizer"])
            sched2.load_state_dict(s2_tstate["scheduler"])
            if scaler2 is not None and s2_tstate.get("scaler"):
                scaler2.load_state_dict(s2_tstate["scaler"])
            if s2_tstate.get("torch_rng") is not None:
                try:
                    torch.random.set_rng_state(s2_tstate["torch_rng"])
                except RuntimeError:
                    pass
            s2_step = int(s2_tstate.get("step", 0))
            s2_epoch = int(s2_tstate.get("epoch", 0))
            s2_batches_done = s2_tstate.get("batches_done")
        s2_best_der = _resolve_best_der(out_dir, "stage2", s2_tstate)
        _run_stage(
            "stage2",
            model,
            tok,
            train_ds,
            collator,
            val_lines,
            opt2,
            sched2,
            scaler2,
            ac_dtype,
            args,
            args.stage2_steps,
            log_path,
            out_dir,
            start_step=s2_step,
            start_epoch=s2_epoch,
            start_batches_done=s2_batches_done,
            best_der=s2_best_der,
            bidir_ratio=args.optional_bidir_ratio,
        )

    diac_corpus.close()
    if plain_corpus is not None:
        plain_corpus.close()
    print(f"[Done] Training finished. Logs & checkpoints saved in {out_dir}")


if __name__ == "__main__":
    main()
