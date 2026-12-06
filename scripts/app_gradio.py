"""Gradio web UI for testing QwenFDA (diacritization, generation, correction, partial completion)."""

import argparse
import re
import threading
import unicodedata
import torch

from _common import (
    build_offline_tiny_qwen,
    configure_utf8_stdio,
    parse_dtype,
    resolve_path,
)
from fda_qwen import (
    CHAR2ID,
    ID2MARKS,
    MAX_SLOTS,
    N_CLS,
    OTHER,
    TATWEEL,
    QwenFDA,
    align_slots,
    collate,
    diacritize_long_text,
    encode,
    factorize,
    generate_diacritized,
    get_pad_id,
    is_mark,
    load_fda_checkpoint,
    rebuild_text,
)
from fda_qwen.inference import _infer_autocast_ctx, _predict_token_slots


def _load_model(args):
    has_cuda = torch.cuda.is_available()
    if args.dtype == "auto":
        dt = (
            torch.float32
            if (args.offline_tiny or not has_cuda)
            else (torch.float16 if args.load_in_4bit else torch.bfloat16)
        )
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
        ckpt_dir = resolve_path(args.checkpoint)
        meta = load_fda_checkpoint(model, ckpt_dir, is_trainable=False)
        print(f"[Gradio] Loaded checkpoint from {ckpt_dir} (meta={meta})")
    model.eval()
    return model, tok


def _extract_raw_marks(text: str):
    """Return NFC surface string and exact per-surface-char combining mark strings."""
    text = unicodedata.normalize("NFC", text)
    surf, marks = [], []
    for ch in text:
        if ch == TATWEEL:
            continue
        if is_mark(ch):
            if marks:
                marks[-1] += ch
        else:
            surf.append(ch)
            marks.append("")
    return "".join(surf), marks


def _run_chunked(tok, text: str, fn, max_chunk_tokens: int = 384) -> str:
    if not text.strip():
        return ""
    def _ntok(s: str) -> int:
        return len(tok(factorize(s)[0], add_special_tokens=False)["input_ids"])
    if _ntok(text) <= max_chunk_tokens:
        return fn(text)
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not spans:
        return text
    out_parts = [text[: spans[0][0]]] if spans[0][0] > 0 else []
    start_i = idx = 0
    while idx < len(spans):
        end_word = text[spans[idx][0] : spans[idx][1]]
        at_punct = end_word[-1] in (".", "،", "؛", "!", "؟", ":")
        if not (idx == len(spans) - 1 or (idx - start_i + 1) >= 45 or (at_punct and (idx - start_i + 1) >= 15)):
            idx += 1
            continue
        end_i = idx
        while end_i > start_i:
            if _ntok(text[spans[start_i][0] : spans[end_i][1]]) <= max_chunk_tokens:
                break
            end_i -= 1
        out_parts.append(fn(text[spans[start_i][0] : spans[end_i][1]]))
        if end_i + 1 < len(spans):
            out_parts.append(text[spans[end_i][1] : spans[end_i + 1][0]])
        elif spans[end_i][1] < len(text):
            out_parts.append(text[spans[end_i][1] :])
        start_i = idx = end_i + 1
    return "".join(out_parts)


@torch.no_grad()
def _correct_in_place(model: QwenFDA, tok, noisy_text: str) -> str:
    def _single(chunk: str) -> str:
        device = next(model.parameters()).device
        surface, _ = factorize(chunk)
        _, token_chars = align_slots(tok, surface)
        ids, diac_in, labels, ch_ids = encode(tok, chunk, plain=False)
        if not ids:
            return surface
        batch = collate([(ids, diac_in, labels, ch_ids)], get_pad_id(tok))
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        with _infer_autocast_ctx(model, device):
            ctx = model(**batch_dev, corrupt_p=0.0, drop_p=0.0, tok_drop_p=0.0, mode="causal")["ctx"]
            out_cls = [0] * len(surface)
            for t, own in enumerate(token_chars):
                ar_slots = [s for s, ch in enumerate(batch["char_ids"][0, t].tolist()) if ch >= 2]
                if not ar_slots:
                    continue
                s_idx = torch.tensor(ar_slots, dtype=torch.long, device=device)
                c_idx = batch_dev["char_ids"][0, t, s_idx]
                preds = model.head_logits(ctx[:, t].expand(len(ar_slots), -1), s_idx, c_idx).argmax(dim=-1)
                for s, p in zip(ar_slots, preds.tolist()):
                    out_cls[own[s]] = p
        return rebuild_text(surface, out_cls)

    return _run_chunked(tok, noisy_text, _single)


@torch.no_grad()
def _complete_partial(model: QwenFDA, tok, partial_text: str) -> str:
    def _single(chunk: str) -> str:
        device = next(model.parameters()).device
        surface, cls = factorize(chunk)
        _, raw_marks = _extract_raw_marks(chunk)
        ids, token_chars = align_slots(tok, surface, max_slots=MAX_SLOTS)
        if not ids:
            return surface

        emb = model.lm.get_input_embeddings()(torch.tensor([ids], dtype=torch.long, device=device))
        h_prev = torch.zeros(1, model.lm.config.hidden_size, dtype=torch.float32, device=device)
        past = None
        out_cls = list(cls)

        with _infer_autocast_ctx(model, device):
            for t, own in enumerate(token_chars):
                char_row = [CHAR2ID.get(surface[c], 1) for c in own] if own else [0]
                n_real = len(char_row)
                diac_t, preds_map = _predict_token_slots(
                    model, h_prev + model._tok_feat(emb[:, t]), char_row, n_real, MAX_SLOTS
                )
                for s, c_pos in enumerate(own):
                    if cls[c_pos] > 0:
                        diac_t[0, 0, s] = cls[c_pos] + 1
                    elif s in preds_map:
                        out_cls[c_pos] = preds_map[s]

                if t + 1 < len(ids):
                    ch_t = torch.zeros(1, 1, MAX_SLOTS, dtype=torch.long, device=device)
                    ch_t[0, 0, :n_real] = torch.tensor(char_row, dtype=torch.long, device=device)
                    x_t = emb[:, t : t + 1] + model.fda(diac_t, ch_t).to(emb.dtype)
                    _, h_t, past = model._run_backbone(x_t, past_key_values=past, use_cache=True)
                    h_prev = h_t[:, 0]

        rebuilt = []
        for idx_c, (ch, c) in enumerate(zip(surface, out_cls)):
            if c == OTHER:
                rebuilt.append(ch + raw_marks[idx_c])
            elif 0 <= c < N_CLS:
                rebuilt.append(ch + ID2MARKS[c])
            else:
                rebuilt.append(ch)
        return "".join(rebuilt)

    return _run_chunked(tok, partial_text, _single)


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Launch Gradio UI for QwenFDA.")
    parser.add_argument("--model_name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint dir (e.g. checkpoints/stage2_best).")
    parser.add_argument("--offline_tiny", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--share", action="store_true", help="Create public gradio.live link (recommended on Colab).")
    parser.add_argument("--server_port", type=int, default=7860)
    args = parser.parse_args()

    try:
        import gradio as gr
    except ImportError as exc:
        raise SystemExit("Gradio is not installed. Run: pip install -q gradio") from exc

    model, tok = _load_model(args)
    gpu_lock = threading.Lock()

    def run_diacritize(text: str) -> str:
        if not text.strip():
            return ""
        with gpu_lock:
            return diacritize_long_text(model, tok, text, mode="causal")

    def run_generate(prompt: str, plain_prompt: bool, chat_mode: bool, max_new_tokens: int, temperature: float, top_p: float) -> str:
        if not prompt.strip():
            return ""
        with gpu_lock:
            return generate_diacritized(
                model,
                tok,
                prompt,
                max_new_tokens=int(max_new_tokens),
                plain_prompt=plain_prompt,
                temperature=float(temperature),
                top_p=float(top_p),
                chat=chat_mode,
            )

    def run_correct(text: str, method: str) -> str:
        if not text.strip():
            return ""
        with gpu_lock:
            if method == "Strip & Re-diacritize":
                return diacritize_long_text(model, tok, text, mode="causal")
            return _correct_in_place(model, tok, text)

    def run_partial(text: str) -> str:
        if not text.strip():
            return ""
        with gpu_lock:
            return _complete_partial(model, tok, text)

    with gr.Blocks(title="Arabic FDA (Qwen3-4B)") as demo:
        gr.Markdown("# Arabic Morphology-Aware LLM (FDA + Qwen3)")
        with gr.Tabs():
            with gr.Tab("1. Diacritize Text"):
                in_d = gr.Textbox(label="Undiacritized Arabic Text", lines=4, rtl=True, placeholder="اكتب النص العربي هنا...")
                btn_d = gr.Button("Diacritize", variant="primary")
                out_d = gr.Textbox(label="Diacritized Output", lines=4, rtl=True)
                btn_d.click(run_diacritize, inputs=[in_d], outputs=[out_d])

            with gr.Tab("2. Generate Diacritized Text"):
                in_g = gr.Textbox(label="Prompt", lines=3, rtl=True, placeholder="هل تعرف حديث المؤمن القوي؟")
                with gr.Row():
                    plain_g = gr.Checkbox(label="Plain (undiacritized) prompt", value=True)
                    chat_g = gr.Checkbox(label="Chat / Assistant mode (Qwen3)", value=True)
                    max_tok_g = gr.Slider(8, 256, value=128, step=8, label="Max new tokens")
                    temp_g = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature (0 = greedy)")
                    top_p_g = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
                btn_g = gr.Button("Generate", variant="primary")
                out_g = gr.Textbox(label="Generated Diacritized Continuation", lines=5, rtl=True)
                btn_g.click(run_generate, inputs=[in_g, plain_g, chat_g, max_tok_g, temp_g, top_p_g], outputs=[out_g])

            with gr.Tab("3. Correct Diacritization"):
                in_c = gr.Textbox(label="Text with Wrong Diacritics", lines=4, rtl=True)
                method_c = gr.Radio(
                    ["In-place Correction", "Strip & Re-diacritize"],
                    value="In-place Correction",
                    label="Correction Mode",
                )
                btn_c = gr.Button("Correct", variant="primary")
                out_c = gr.Textbox(label="Corrected Output", lines=4, rtl=True)
                btn_c.click(run_correct, inputs=[in_c, method_c], outputs=[out_c])

            with gr.Tab("4. Complete Partial Diacritization"):
                in_p = gr.Textbox(label="Partially Diacritized Text", lines=4, rtl=True, placeholder="كَتَبَ الطَّالِبُ الدرس في المكتبة")
                btn_p = gr.Button("Complete Missing Diacritics", variant="primary")
                out_p = gr.Textbox(label="Completed Output", lines=4, rtl=True)
                btn_p.click(run_partial, inputs=[in_p], outputs=[out_p])

    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=args.server_port, share=args.share)


if __name__ == "__main__":
    main()

