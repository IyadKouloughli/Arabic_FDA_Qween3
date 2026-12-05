# Arabic FDA on Pretrained Qwen3 (`Qwen/Qwen3-4B-Base`)

Implementation of the **Factorized Diacritics Architecture (FDA)** on top of pretrained causal **`Qwen/Qwen3-4B-Base`** (supporting 4-bit QLoRA in `fp16` on a 16 GB T4 GPU and `bfloat16` + LoRA on L4/A100), strictly following [`Decoder_Based_Model/FDA_on_Pretrained_Qwen_Implementation_Specification_v3.md`](Decoder_Based_Model/FDA_on_Pretrained_Qwen_Implementation_Specification_v3.md).

> **Note:** [`Decoder_Based_Model/`](Decoder_Based_Model/) contains the specification documents only and is kept read-only.

## Layout

```text
Arabic_FDA_Qween3/
├── Decoder_Based_Model/          # Specification .md files (untouched)
├── data/                         # Clean deduplicated 5M diac + 2.5M plain + val + eval_datasets (Drive-ready)
├── fda_qwen/                     # Core package (factorize, align_slots, QwenFDA, inference, metrics, preflight, data)
├── scripts/
│   ├── prepare_clean_mix.py      # Builds 7-step cleaned, strict >=65%/zero-bare-word ~5M dataset in data/
│   ├── run_preflight.py          # Section 13 validation suite (Checks 1-9 + check_real_model)
│   ├── train.py                  # Stage 1 & Stage 2 QLoRA/LoRA trainer with Drive-friendly checkpoints
│   ├── evaluate.py               # unified_eval_datasets DER/WER (+- case) & perplexity benchmark
│   └── diacritize.py             # CLI diacritization & constrained generation
├── tests/
│   └── test_fda_qwen.py          # Offline CPU automated test suite
├── Qwen3_4B_FDA_Colab_T4.ipynb   # Interactive Google Colab T4 notebook
└── requirements.txt
```

## Quick Start

### 1. Local Offline Verification (CPU)
```bash
python -m unittest tests/test_fda_qwen.py -v
python scripts/run_preflight.py --offline_tiny
```

### 2. Google Colab T4 (4-bit QLoRA, `transformers >= 4.51.0`)
Upload `Arabic_FDA_Qween3/` directly to Google Drive (`data/` is already self-contained inside it), open [`Qwen3_4B_FDA_Colab_T4.ipynb`](Qwen3_4B_FDA_Colab_T4.ipynb), or run:

```bash
pip install -r requirements.txt

# 1) Section 13 preflight (small test LM + live Qwen/Qwen3-4B-Base norm & zero-start check)
python scripts/run_preflight.py --model_name Qwen/Qwen3-4B-Base --load_in_4bit --dtype fp16

# 2) Measure 100-step Stage 1 throughput first (or prototype with --model_name Qwen/Qwen3-0.6B-Base)
python scripts/train.py \
  --model_name Qwen/Qwen3-4B-Base --load_in_4bit --dtype fp16 \
  --stage stage1 --stage1_steps 100 --log_every 10 \
  --batch_size 2 --grad_accum 8 --max_seq_len 384 \
  --plain_ratio 0.30 --output_dir checkpoints/qwen3_4b_t4

# 3) Full Stage 2 QLoRA from Stage 1 checkpoint
python scripts/train.py \
  --model_name Qwen/Qwen3-4B-Base --load_in_4bit --dtype fp16 \
  --stage stage2 --resume checkpoints/qwen3_4b_t4/stage1_best \
  --stage2_steps 2000 --batch_size 2 --grad_accum 8 --max_seq_len 384 \
  --output_dir checkpoints/qwen3_4b_t4

# 4) Evaluate DER/WER (+- case endings) and LM perplexity drift
python scripts/evaluate.py \
  --model_name Qwen/Qwen3-4B-Base --load_in_4bit --dtype fp16 \
  --checkpoint checkpoints/qwen3_4b_t4/stage2_best --eval_ppl
```

### 3. L4 / A100 (`bfloat16` + LoRA)
Omit `--load_in_4bit` and use `--dtype bf16` (Stage 2 remains LoRA-only for 4B).

