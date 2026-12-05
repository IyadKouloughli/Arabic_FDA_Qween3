# FDA on a Pretrained Decoder (`Qwen/Qwen3-4B-Base`): Implementation Specification

Version 4.1 (`_v3.md` — updated from `v2.md` for `Qwen/Qwen3-4B-Base`, QLoRA/PEFT compatibility, unit-scale context normalization, complete preflight checks, and realistic T4 data budgeting). Audience: an AI or engineer who must implement this exactly, without asking questions.

## 0. Changes since `v2.md` (and target model switch to `Qwen/Qwen3-4B-Base`)

This specification updates [FDA_on_Pretrained_Qwen_Implementation_Specification_v2.md](FDA_on_Pretrained_Qwen_Implementation_Specification_v2.md) for **`Qwen/Qwen3-4B-Base`** (`Qwen3ForCausalLM`) and resolves all implementation bugs and hardware/API mismatches found across pre-implementation verification passes:

1. **Target base model switched to `Qwen/Qwen3-4B-Base` (Sections 1, 3, 9, 11, 16):**
   - Uses **`Qwen/Qwen3-4B-Base`** (Apache-2.0, `hidden_size = 2560`, `36` layers, `32` Q heads / `8` KV heads, `head_dim = 128`, `intermediate_size = 9728`, `vocab_size = 151936`, `tie_word_embeddings = True`, `max_position_embeddings = 32768`, `bos_token_id = eos_token_id = 151643` `<|endoftext|>`), rather than the chat/hybrid-thinking checkpoint `Qwen/Qwen3-4B` (which adds `<|im_start|>`, `<|im_end|>`, and `<think>` alignment that interferes with raw-text pretraining/diacritization).
   - Requires **`transformers >= 4.51.0`** (with version-safe `dtype` vs `torch_dtype` handling for `transformers >= 4.56` / `5.x`) and taps 3 depths (`tap_indices = [11, 23]` + `last_hidden_state` for 36 layers).
2. **Balanced unit-scale context & head inputs (Sections 9, 16, 18.7):**
   - `h_feat` passes through `F.layer_norm(..., (d,))` (std `1.0`), whereas frozen `emb` (~`0.02–0.05`), `slot` (`std=0.02`), and `fda.char` (`std=0.02`) are ~20–50x smaller. Wait-free training without normalization suppresses the current token's identity and letter/slot signal inside `ctx` and `head_logits`.
   - Added `_tok_feat(emb) = F.layer_norm(emb.float(), (d,))` everywhere `ctx` is built (`forward`, `_decode_token_sequence`, `generate_diacritized`), and normalized `self.slot(slot_idx)` and `self.fda.char(char_idx)` with `F.layer_norm(..., (d,))` in `head_logits` so all four components enter the head at unit scale.
3. **T4 16 GB VRAM, 4-bit `dtype` alignment, inference autocast & budget (Sections 11, 13, 16, 18.2, 18.5):**
   - Unlike `Qwen2.5-0.5B`, `Qwen/Qwen3-4B-Base` has ~4.0B params (~16.1 GB in `fp32`, ~8.04 GB in `fp16`/`bf16`) and was natively pretrained in **`bfloat16`**. Full `fp32` OOMs both a 16 GB T4 and free Colab CPU RAM (~12.7 GB), and raw `fp16` risks activation overflow (`> 65504`).
   - **Recommended:** run **LoRA-only** Stage 2 in **`bfloat16`** on L4 (24 GB) / A100 (40–80 GB) without `GradScaler` (unfreezing all ~3.6B transformer block params requires ~44–65 GB in AdamW states before activations, exceeding L4/A100-40GB); on a **16 GB T4**, use **4-bit QLoRA (`bitsandbytes` NF4, `fp16` compute)** with `GradScaler`, keeping `fda`, `slot`, `head`, `layer_weights`, and LoRA weights in `float32`.
   - `QwenFDA.__init__` passes `dtype`/`torch_dtype` in **both** `load_in_4bit=True` and `load_in_4bit=False` paths; `_chunked_lm_loss` and `generate_diacritized` cast hidden states to `lm_head`'s dtype; and `_infer_autocast_ctx` wraps `diacritize_causal`, `diacritize_prefix`, `diacritize_bidirectional`, and `generate_diacritized` in matching CUDA autocast so 4-bit models (`fp32` `embed_tokens` + `fp16` linear layers) never fail SDPA mask dtype checks.
   - Stage 1 still backpropagates through all 36 frozen layers because `fda` enters at layer 0; Section 11/18.2 now recommend **30–50% plain Arabic** in the T4/L4 mix (starting with **1–3M diacritized words** on T4, prototyping on `Qwen/Qwen3-0.6B-Base` / `1.7B-Base` first, and measuring the first 100 steps).
4. **PEFT / QLoRA-safe `freeze_base()` & quantized guard (Sections 11, 13 & 16):**
   - `freeze_base(True)` freezes all `self.lm` parameters (Stage 1). `freeze_base(False)` detects `PeftModel` (`hasattr(self.lm, 'peft_config')`) so Stage 2 with LoRA/QLoRA unfreezes **only** `'lora_'` adapters while keeping base/4-bit weights, `embed_tokens`, and `lm_head` frozen (`Rule 1`), enables `enable_input_require_grads()` when gradient checkpointing is active, and raises a clear `ValueError` if called on a 4-bit/8-bit model without PEFT attached.
5. **Separated `none` (`1`) from `UNKNOWN` (`19`) + partial-diacritics training (`tok_drop_p`) (Sections 3, 6, 8, 9, 11, 16, 18.4):**
   - `FDAEmbedding` uses `n_in = 20`: `0` = padding, `1..17` = `class_id + 1` (`1` = explicit `none`), `18` = `OTHER_IN`, and **`19` = `UNK_IN`** (neutral/missing slot used for `plain=True`, dropout, `mode='bidirectional'`, punctuation/digits `char_id < 2`, and empty-owned/separator tokens).
   - Added token-level dropout **`tok_drop_p`** (alongside sequence-level `drop_p`) in `QwenFDA.forward` so the model trains on partial-diacritic mixtures (`1..17` and `19` inside the same sequence) while keeping `diac_labels`.
6. **Complete preflight verification & real-model check (Sections 13 & 16):**
   - `run_preflight_checks(tok=None, texts=None, real_model=None)` now verifies Checks 1–9 end-to-end: alignment, round-trip, mark coverage, `fp32` zero-start & `_chunked_lm_loss` parity, Stage 1/2 freeze + safe `_StubQuantLM` quantized guard (avoiding writable `is_loaded_in_4bit` assumptions), `tok_drop_p` & `corrupt_inputs` hygiene, **randomized non-zero `fda`** before no-leakage & KV-cache equivalence (`diacritize_causal` vs full `forward`), FA2 guard, and DER/WER.
   - Added `check_real_model(model, tok)` to verify step-0 `fda` zero output, `lm_loss` parity, and `<|endoftext|>` embedding norm vs strided median vocab norm directly on the loaded `Qwen/Qwen3-4B-Base` checkpoint.
7. **Fixed `generate_diacritized` vs `align_slots` split UTF-8 mismatch, sampling, & `get_sep_id` (Sections 6, 12, 16):**
   - `align_slots` assigns each non-space character to the **last (completing)** token whose offset span covers it (`owner[c] = t`), matching incremental `.rstrip('\ufffd')` decoding in `generate_diacritized`.
   - `generate_diacritized` supports `temperature` and `top_p` sampling (`temperature <= 0.0` greedy), stops cleanly on Qwen3 stop tokens, and prevents empty-prompt `<|im_end|>` bugs. `get_sep_id` falls back to `tok.eos_token_id` (`<|endoftext|>`, ID `151643`) rather than non-existent `<|fim_sep|>` or `<|im_end|>`. Prefix and bidirectional modes are framed as **optional** extensions.
8. **Fixed `mode='bidirectional'` `mask_4d` dtype crash & dataset/batch edge cases (Sections 7, 9, 11, 16):**
   - `mask_4d` uses `_active_compute_dtype(emb)` (or `bnb_4bit_compute_dtype` when un-autocasted 4-bit) instead of `emb.dtype` and rejects `flash_attention_2`.
   - `CORRUPT_TABLE` is a non-persistent buffer on `QwenFDA`, `collate` validates non-empty homogeneous batches, blank lines are filtered before `collate`, and `_chunked_lm_loss` returns `float32` zero on `n_valid == 0`.

## 1. Purpose and rules for the implementer

Goal: make a pretrained decoder-only language model (`Qwen/Qwen3-4B-Base`) aware of Arabic diacritics, without changing its tokenizer, vocabulary, layers, or output head.

Hard rules:

1. Never resize, replace, or train the original token embedding table or the `lm_head`. Keep both frozen in every stage.
2. The new modules must start as an exact no-op: at step 0 (verified in `float32`, `eval()` mode on a small `Qwen3Config` test model, plus consistency check on the target model) the language-model loss must equal the loss of the unmodified base model within `1e-5`.
3. Follow the tensor shapes in this document exactly.
4. Run every check in section 13 before any training.
5. Use the same `factorize`, `align_slots`, and `encode` functions at training time and at inference time.

## 2. The idea in plain words

A diacritized Arabic text contains two kinds of information: the letters, and the diacritics (short vowels, shadda, sukun, tanwin). The pretrained model knows letters and words very well, but it was trained mostly on text without diacritics. So we split every text into two streams:

- Surface stream: the letters only, with all diacritics removed. This is given to the original tokenizer and the original embedding table, exactly as the model expects.
- Diacritic stream: for every letter, one class out of 17 describing its diacritics (for example fatha, or shadda plus kasra, or none).

Example: the word كَتَبَ is split into the surface كتب and the diacritic classes `[fatha, fatha, fatha]`.

The original tokenizer turns the surface into tokens. Each token owns some characters, so it also owns those characters' diacritic classes. For each token we build one extra vector from its diacritics and add it to the normal token embedding. The extra vector starts at zero, so the model begins as the original pretrained model and slowly learns to use the diacritics.

No new tokens are added to the vocabulary. The diacritics have their own tiny lookup tables that are used only on the input side.

## 3. Notation

- `B`: batch size. `L`: number of tokens in a sequence. `d`: hidden size of the model (`2560` for `Qwen/Qwen3-4B-Base`).
- `S = 16`: maximum number of diacritic slots per token (one slot per owned non-space character, capped at 16).
- `C = 17`: number of predicted diacritic classes (ids `0` to `16`).
- Input diacritic ids (`diac_in`, shape `[B, L, S]`):
  - `0`: padding slot
  - `1..17`: class id `+ 1` (`1` = explicit `none`, `2..17` = diacritic classes `1..16`)
  - `18` (`OTHER_IN`): unknown mark combination
  - `19` (`UNK_IN`): neutral/missing diacritic (`plain=True`, sequence-level `drop_p`, `mode='bidirectional'`, punctuation/digits `char_id < 2`, empty-owned/separator tokens)
- Diacritic labels (`diac_labels`, shape `[B, L, S]`): class id `0` to `16` for Arabic letters (`char_ids >= 2`), and `-100` means ignore (padding slots, `OTHER`, plain-text lines, and non-Arabic characters with `char_ids < 2`).
- Character ids (`char_ids`, shape `[B, L, S]`): the surface character in each slot. `0` means padding (or empty-owned/separator token), `1` means a character not in the Arabic letter table (punctuation, digits, Latin, unknown), `2` and above are the Arabic letters (`N_CHARS = 45`, ids `0..44`).

## 4. The 17 diacritic classes

| Id | Marks on the letter | Unicode |
|---|---|---|
| 0 | none | none |
| 1 | fatha | U+064E |
| 2 | damma | U+064F |
| 3 | kasra | U+0650 |
| 4 | sukun | U+0652 |
| 5 | shadda | U+0651 |
| 6 | tanwin fath | U+064B |
| 7 | tanwin damm | U+064C |
| 8 | tanwin kasr | U+064D |
| 9 | shadda + fatha | U+0651 U+064E |
| 10 | shadda + damma | U+0651 U+064F |
| 11 | shadda + kasra | U+0651 U+0650 |
| 12 | shadda + tanwin fath | U+0651 U+064B |
| 13 | shadda + tanwin damm | U+0651 U+064C |
| 14 | shadda + tanwin kasr | U+0651 U+064D |
| 15 | superscript alef | U+0670 |
| 16 | shadda + superscript alef | U+0651 U+0670 |

Every Arabic combining mark is removed from the surface text, so no stray sign is left among the letters. These are the code points U+0610 to U+061A, U+064B to U+065F, U+0670, U+06D6 to U+06DC, U+06DF to U+06E4, U+06E7, U+06E8, and U+06EA to U+06ED. The tatweel U+0640 is also removed. Marks on one letter are looked up as a set, so their order in the source does not matter. The superscript alef U+0670 has its own two classes (15 and 16).

Unknown combinations (for example Quranic small signs, U+06E1, or vowel plus U+0670) are not mapped to class 0, because that would create a false "no diacritic" label. They get the input-only class `OTHER` (`17` inside `factorize`, `OTHER_IN = 18` in `diac_in`), and their label is `-100`, so the loss ignores them. **Classical Uthmani Quran extensions (`U+06E1` sukun, `vowel + U+0670` classes) are intentionally not implemented here** because the model is not trained on Quran data (Hadith + Tashkeela + plain Arabic only); if Quran training is added later, map `U+06E1` to sukun or replace the single class head with three small heads (vowel/tanwin, shadda, superscript alef).

## 5. Step A: factorize the text

Input: one string (diacritized or plain). Output: the `surface` string and a list of class ids with exactly one entry per surface character (spaces and punctuation included, with class `0`).

Algorithm:

1. Apply Unicode `NFC` normalization first (`unicodedata.normalize("NFC", text)`). This composes canonically decomposed hamza and maddah sequences (`ا + U+0653 -> آ`, `ا + U+0654 -> أ`, `ا + U+0655 -> إ`, `و + U+0654 -> ؤ`, `ي + U+0654 -> ئ`) regardless of mark order so they stay base letters instead of losing their hamza/maddah into `OTHER`.
2. Walk through the characters. If the character is the tatweel (`U+0640`), skip it. If the character is a combining mark (section 4), add it to the mark set of the previous surface character (ignore it if there is no previous character). Otherwise append it to `surface` and start an empty mark set.
3. Convert each mark set to its class id using the table in section 4, with `OTHER` (`17`) for unknown combinations.

Important distinction on normalization: **Unicode `NFC` is safe and required** because tokenization and offset mapping (section 6) run on the `surface` string returned by `factorize`, so `NFC` never shifts token offsets. By contrast, **do not apply orthographic normalization** (no alef unification `أ/إ/آ -> ا`, no `ة -> ه`, no `ى -> ي`) and **do not apply `NFKC`**, because those change Arabic orthography and compatibility forms.

## 6. Step B: tokenize the surface and align the diacritics

1. Load the original fast tokenizer of the model with `use_fast=True` (it must support `return_offsets_mapping=True`).
2. Tokenize the `surface` string only, with `add_special_tokens=False` and `return_offsets_mapping=True`. Never tokenize the diacritized text.
3. For each token with character range `(a, b)` in `surface`, assign each non-whitespace character `c` in `[a, b)` to `owner[c] = t` (**last-completing token wins**). Group characters by `owner[c]` in index order and truncate each token's owned list to `max_slots` (`16`).
   - Why **last** token wins instead of first: Qwen uses byte-level BPE, where one 2-byte Arabic letter can be split across two tokens `(t1, t2)`. During incremental generation (`generate_diacritized`), the character only finishes UTF-8 decoding when `t2` arrives; making `t2` own the completed letter keeps training (`align_slots`) and incremental generation 100% synchronized (and gives the model both bytes before predicting the letter's diacritic).
   - Skipping whitespace guarantees slot 0 is always a non-space character, never a leading space.
4. Let `own` be the token's owned character indices. Let `ch_ids = [CHAR2ID.get(surface[c], 1) for c in own]`.
   - When `plain=False` (diacritized text):
     - `in_slots`: `[UNK_IN if ch_id < 2 else cls[c] + 1 for c, ch_id in zip(own, ch_ids)]` (`18` for `OTHER`, `19` for punctuation/digits/non-Arabic `ch_id < 2`).
     - `labels`: `[-100 if (cls[c] == OTHER or ch_id < 2) else cls[c] for c, ch_id in zip(own, ch_ids)]`. Setting `-100` when `ch_id < 2` prevents punctuation, digits, and Latin characters from receiving class `0` labels.
   - When `plain=True` (undiacritized training text and undiacritized inference prompts):
     - `in_slots`: `[UNK_IN] * len(own)` (neutral per-letter slots `19`).
     - `labels`: `[-100] * len(own)` (all labels ignored).
   - In both modes, `chars` is `ch_ids` (per-letter character ids).
5. If a token owns no non-space character (for example a pure-whitespace token, separator token, or the incomplete first byte of a split character), its `in_slots` are `[UNK_IN]`, its `chars` are `[0]`, and its `labels` are `[]` (no loss).

Use the same `factorize`, `align_slots`, and `encode` functions at training time (`plain=False` for diacritized corpora, `plain=True` for plain Arabic) and at inference time (`plain=True` for undiacritized prompts). Skip blank or whitespace-only lines (`if not ids: continue`) so empty sequences never reach `collate`.

Example with the surface `كتب` owned entirely by one token:
- `plain=False` on `كَتَبَ`: `in_slots = [2, 2, 2]`, `labels = [1, 1, 1]`, `chars = [CHAR2ID['ك'], CHAR2ID['ت'], CHAR2ID['ب']]`.
- `plain=True` on `كتب`: `in_slots = [19, 19, 19]`, `labels = [-100, -100, -100]`, `chars = [CHAR2ID['ك'], CHAR2ID['ت'], CHAR2ID['ب']]`.

## 7. Step C: build padded tensors

For a homogeneous batch of non-empty encoded examples (`len(ids) > 0`, all 4-tuples from `encode` or all 5-tuples from `encode_prefix_pair`), build:

- `input_ids` `[B, L]`: padded with `get_pad_id(tok)` (uses `tok.pad_token_id`, falling back to `tok.eos_token_id` such as `151643` on `Qwen/Qwen3-4B-Base`).
- `attention_mask` `[B, L]`: `1` for real tokens, `0` for padding.
- `diac_in` `[B, L, S]`: zeros, filled with each token's `in_slots`.
- `char_ids` `[B, L, S]`: zeros, filled with each token's `chars`.
- `diac_labels` `[B, L, S]`: filled with `-100`, then each token's `labels`.
- Optional `lm_labels` `[B, L]`: only needed when masking loss on prefix tokens (default when omitted: `input_ids` with padded positions set to `-100`).

For lines of ordinary undiacritized Arabic text (used to avoid forgetting), encode them with `encode(tok, line, plain=True)`. This guarantees the exact same per-letter `in_slots` (`19` = `UNK_IN` per owned character) and `char_ids` that an undiacritized prompt gets at inference time, while keeping every entry of `diac_labels` at `-100`.

## 8. Step D: the diacritic embedding module (`FDAEmbedding`)

Parameters (kept in `float32`):

- `diac`: `Embedding(20, d)` with `padding_idx=0`. Rows: `0` padding, `1..17` classes `0..16` (`1` = explicit `none`), `18` `OTHER_IN`, `19` `UNK_IN`. Row `0` is zero; other rows are `normal(0, 0.02)`.
- `pos`: `Embedding(16, d)`, `normal(0, 0.02)`. Tells which character inside the token a slot belongs to.
- `char`: `Embedding(45, d)` with `padding_idx=0`, `normal(0, 0.02)`, row `0` zero. Tells which character sits in the slot (`0` padding/empty-owned, `1` non-Arabic/unknown, `2..44` the Arabic letter table).
- `mlp`: `Linear(3d, d)`, `GELU`, `Linear(d, d)`. The last `Linear` has weight and bias initialized to zero.

Forward, inputs `diac_ids [B, L, S]` and `char_ids [B, L, S]`:

1. Find the real slots: `(b, t, s) = (diac_ids != 0).nonzero(as_tuple=True)`. Only these slots are processed (if none, return zeros of shape `[B, L, d]`).
2. Under `torch.amp.autocast(device_type=..., enabled=False)` so the module stays strictly `float32` even inside an outer `fp16`/`bf16` autocast context:
   `e = concat(diac(diac_ids[b, t, s]), pos(s), char(char_ids[b, t, s]))`, shape `[N, 3d]`.
3. `h = mlp(e.float())`, shape `[N, d]`.
4. Sum the `h` vectors of each token (`index_add_` into a float32 zero tensor of shape `[B*L, d]`) and reshape to `[B, L, d]`. Padding slots are never processed, so they contribute nothing.

Because the last layer of `mlp` is zero-initialized, the output is identically zero at step 0.

## 9. Step E: the full model (`QwenFDA`)

Components: the pretrained causal LM (`self.lm`), `self.fda` (`FDAEmbedding`), `self.slot` (`Embedding(16, d)`, `normal(0, 0.02)`), a 3-depth scalar layer mix `self.layer_weights` (`Parameter(zeros(3))` over tapped intermediate layers + final hidden state), a non-persistent `corrupt_table` buffer, and a diacritic head: `Linear(d, d)`, `GELU`, `LayerNorm(d)`, `Linear(d, 17)`. The head reuses `self.fda.char`.

Forward pass (`mode='causal'` default, or `mode='bidirectional'`):

1. `emb = self.lm.get_input_embeddings()(input_ids)`, shape `[B, L, d]`.
2. **Input corruption & diacritic dropout (training, causal mode only):**
   - With probability `corrupt_p` per token (`0.1` default, only when `diac_labels is not None`), `corrupt_inputs` replaces **only labeled Arabic letter slots** (`(diac_labels != -100) & (char_ids >= 2) & (1 <= diac_in <= 17)`) with plausible wrong marks sampled from `self.corrupt_table` (consonants swap within vowel/shadda/tanwin neighborhoods; `أ` only among `{none, fatha, damma, sukun}`; `إ` only `{none, kasra}`; `ة` only vowels/tanwin; `ا`, `آ`, `ى`, `ٱ` never corrupted; `و` and `ي` remain corruptible because they carry short vowels/sukun/shadda as consonants/glides in addition to long vowels). Plain-text lines (`UNK_IN`), padding, punctuation, digits, and `OTHER_IN` slots are never modified.
   - Sequence-level dropout `drop_p` (`0.0` default, or `0.1` in mixed training): drops all non-zero `diac_in` slots of selected sequences to `UNK_IN` (`19`) while keeping `diac_labels`.
   - Token-level partial dropout `tok_drop_p` (`0.0` default, or `0.15` in causal training when `diac_labels is not None`): drops individual labeled tokens to `UNK_IN` (`19`) while keeping `diac_labels`, teaching partial-diacritics completion (`1..17` mixed with `19` inside the same sequence).
3. **Fusion:** `x = emb + self.fda(diac_in, char_ids).to(emb.dtype)`.
4. **Memory-efficient backbone call (no `output_hidden_states=True`, no full `[B, L, V]` logits):**
   - Call the transformer backbone directly (`base.model` for Qwen3/Qwen2/Llama/Mistral, or `base.transformer` for GPT/Jais-style models), using lightweight forward hooks on two intermediate layers (`tap_indices`, around 1/3 and 2/3 depth: layers `11` and `23` of `36` in `Qwen/Qwen3-4B-Base`) plus `bb_out.last_hidden_state`.
   - Standardize each of the 3 tapped tensors with parameter-free `F.layer_norm(f.float(), (d,))` and combine via `softmax(self.layer_weights.float())` to obtain `h_feat` (`[B, L, d]`, float32).
5. **Context & LM loss by mode:**
   - Normalized token identity helper: `self._tok_feat(emb) = F.layer_norm(emb.float(), (d,))` (`autocast` disabled). Because `h_feat` already passes through `F.layer_norm(..., (d,))` (std `1.0`), whereas frozen `emb` vectors typically have std ~`0.02–0.05`, normalizing `emb` prevents `h_feat` from drowning out the current token's identity (and eliminates the `t = 0` vs `t >= 1` scale jump).
   - **Causal mode (`mode='causal'`):**
     - `ctx = F.pad(h_feat[:, :-1], (0, 0, 1, 0)) + self._tok_feat(emb)`, shape `[B, L, d]`.
     - `lm_labels` defaults to `input_ids.masked_fill(attention_mask == 0, -100)`.
     - Compute `lm_loss` via `_chunked_lm_loss`: flatten shifted `last_hidden[:, :-1]` and `lm_labels[:, 1:]`, keep only valid positions (`shift_y != -100`), cast each hidden chunk to `lm_head`'s parameter dtype (`h_chunk.to(lm_dtype)`), and accumulate `F.cross_entropy(lm_head(h_chunk.to(lm_dtype)).float(), y_chunk, reduction='sum')` in chunks of `lm_chunk_size` (`512` default) wrapped with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when training, divided by valid token count.
   - **Bidirectional mode (`mode='bidirectional'`):**
     - Guard that `_attn_implementation != 'flash_attention_2'` (requires `'sdpa'` or `'eager'`).
     - Force neutral input diacritics (`diac_in = torch.where(diac_in != 0, UNK_IN, 0)`) so zero label information enters the input.
     - Expand the 2D `attention_mask` into a 4D non-causal padding mask `[B, 1, L, L]` in `_active_compute_dtype(emb)` (or `bnb_4bit_compute_dtype` when un-autocasted 4-bit), avoiding dtype mismatch crashes or `-inf` overflows when `embed_tokens` is `float32`.
     - `ctx = h_feat + self._tok_feat(emb)` (reads `h_feat[t]` directly; safe because input diacritics are all `UNK_IN`).
     - `lm_loss = None` (next-token LM loss is invalid under full attention).
6. **Diacritic loss (shared by both modes):**
   - Select labeled Arabic letter slots only: `b, t, s = ((diac_labels != -100) & (char_ids >= 2)).nonzero(as_tuple=True)`.
   - Compute `logits = self.head_logits(ctx[b, t], s, char_ids[b, t, s])` in `float32` (`autocast` disabled), normalizing `self.slot(s)` and `self.fda.char(char_ids[b, t, s])` via `F.layer_norm(..., (d,))` before adding to `ctx[b, t]` so `ctx`, `slot`, and `char` enter `self.head` at matched unit scale (`shape [N, 17]`).
   - `diac_loss = F.cross_entropy(logits.float(), diac_labels[b, t, s])`.
   - `loss = diac_loss if lm_loss is None else lm_loss + self.diac_weight * diac_loss`.

## 10. Losses

`total = lm_loss + w * diac_loss`, with `w = 1.0` as the default (in `mode='bidirectional'`, `total = diac_loss`). Lower `w` (`0.3`) if the language loss degrades; raise it if the diacritic loss stays flat.

## 11. Training procedure

Stage 1 (new modules only): call `model.freeze_base(True)` so all parameters of `self.lm` are frozen. Train `fda`, `slot`, `head`, and `layer_weights`. `AdamW`, learning rate `1e-3`, weight decay `0.01`, warmup of 3 percent of steps, 1 to 3 epochs over the diacritized data.
- **T4 throughput note:** Because `self.fda` feeds the *input* of the 36-layer model, Stage 1 still backpropagates (with gradient checkpoint recomputation) through all 36 frozen layers of `Qwen/Qwen3-4B-Base`. Measure throughput on the first 100 steps and budget epochs accordingly; for fast pipeline prototyping on a T4, you can test first on `Qwen/Qwen3-0.6B-Base` or `Qwen/Qwen3-1.7B-Base` (identical architecture/tokenizer) before scaling to `4B-Base`.

Stage 2 (LoRA/QLoRA + new modules):
- **On a 16 GB Colab T4 (QLoRA recommended):** load `Qwen/Qwen3-4B-Base` with `load_in_4bit=True` (`BitsAndBytesConfig` NF4, `bnb_4bit_compute_dtype=torch.float16`, explicit `dtype=torch.float16`), attach PEFT LoRA (`r=16`, `lora_alpha=32` on `q_proj, k_proj, v_proj, o_proj` and optionally `gate_proj, up_proj, down_proj`), then call `model.freeze_base(False)`. `freeze_base(False)` automatically keeps base/4-bit weights, `embed_tokens`, and `lm_head` frozen (`requires_grad=False`) while unfreezing only `lora_` weights and enabling `enable_input_require_grads()` (and raises `ValueError` if called on a quantized model without PEFT).
- **On an L4 (24 GB) / A100 (40–80 GB) (`bfloat16`, LoRA only for 4B):** load with `dtype=torch.bfloat16` + PEFT LoRA (`model.freeze_base(False)`). Do **not** unfreeze full transformer blocks of `Qwen/Qwen3-4B-Base` on L4/A100 (`~3.6B` unfrozen block parameters require ~44–65 GB for weights, gradients, and AdamW states before activations; reserve un-PEFT `freeze_base(False)` for `0.6B`/`1.7B` experiments or multi-GPU setups). Do **not** use `GradScaler` with `bfloat16`.
- Learning rate `1e-4` to `2e-4` for LoRA matrices (or `2e-5` if unfreezing blocks on smaller models) and `2e-4` for the new modules. Cosine decay.

Precision summary for `Qwen/Qwen3-4B-Base`:
- **T4 (16 GB, no native `bf16`):** `Qwen/Qwen3-4B-Base` weights in `fp32` are ~16.1 GB (OOMs T4 and free Colab 12.7 GB CPU RAM), and unquantized `fp16` (8.04 GB) risks activation overflow (`> 65504`) because Qwen3 was pretrained in `bfloat16`. Use **`load_in_4bit=True` (`dtype=torch.float16`)** + `torch.amp.autocast('cuda', dtype=torch.float16)` + `torch.amp.GradScaler('cuda')`, keeping all trainable modules (`fda`, `slot`, `head`, `layer_weights`, LoRA) in `float32`. Watch the first 200–300 steps for scaler backoffs/NaNs.
- **L4 / A100:** `dtype=torch.bfloat16` + `torch.amp.autocast('cuda', dtype=torch.bfloat16)` (no `GradScaler`), keeping `fda`, `slot`, `head`, `layer_weights` in `float32`.
- `FDAEmbedding`, `_tok_feat`, `head_logits`, and `h_feat` mixing always run under `autocast(enabled=False)` in `float32`.

Data mix, optional modes & DDP note:
- **Primary mode (causal):** on T4/L4, mix **~30–50% ordinary undiacritized Arabic lines (`encode(..., plain=True)`)** with **~50–70% diacritized lines (`encode(..., plain=False)`)**, plus `corrupt_p=0.1`, `drop_p=0.1`, and **`tok_drop_p=0.15`** (for partial-diacritics coverage). *(Because `lm_loss` still runs on the surface of diacritized lines and `drop_p`/`tok_drop_p` already feed `UNK_IN`, 30–50% plain text preserves LM fluency without multiplying T4 epoch time by 4–5x; you can raise plain share up to 70% only when compute allows.)*
- **Optional prefix / bidirectional modes:** since your existing DeBERTa encoder already handles offline full-context diacritization, prefix and bidirectional modes are optional. If you want bidirectional Stage 2 support, alternate causal batches (70%, mixed diacritized + plain) and `mode='bidirectional'` batches (30%, diacritized lines only) on a Stage 2 LoRA adapter; if you train prefix mode (`encode_prefix_pair`), budget for doubled sequence length (`2L + 1`).
- **DDP:** ensure every training batch includes at least some diacritized lines (or enable `find_unused_parameters=True` in DDP), since an all-`plain=True` batch has `diac_loss = None` and leaves `layer_weights`, `slot`, and `head` with `grad = None` on that step.

Memory note: enable gradient checkpointing (`model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})`, followed by `model.lm.enable_input_require_grads()` when using PEFT), use sequences of 256–512 tokens, small micro-batches with gradient accumulation, and `lm_chunk_size=256` or `512`.

## 12. Inference

All inference functions in section 16 share `factorize`, `align_slots`, and `encode`, and automatically run under `_infer_autocast_ctx(model, device)` so 4-bit QLoRA models (`fp32` `embed_tokens` + `fp16` linear layers) match SDPA mask dtypes without requiring an outer `autocast` block:

1. **Causal diacritization of an undiacritized sentence (`diacritize_causal`):** strip stray marks via `factorize(text)[0]`, align tokens (`align_slots`), and run a single `O(L)` KV-cached left-to-right pass over `t = 0 .. L-1`. At step `t`, `ctx_t = h_prev + _tok_feat(emb[t])` (`h_prev = 0` at `t = 0`) predicts slots with `char_id >= 2` via `head_logits(...).argmax(-1)`. The token's predicted diacritic slots (`preds + 1`, with `UNK_IN` on non-Arabic/empty-owned slots) are passed through `fda` and advanced one step in the KV cache to produce `h_prev` for `t + 1`. Finally `rebuild_text` attaches canonical Unicode marks to the surface.
2. **Autoregressive generation of diacritized text (`generate_diacritized`):** encode the prompt (`plain_prompt=False` for diacritized prompts, `plain_prompt=True` for undiacritized prompts), run it through `_run_backbone(..., use_cache=True)`, then at each step pick `next_id` from `lm_head(last_hidden[:, -1, :].to(lm_dtype))` (greedy when `temperature <= 0.0`, or temperature / `top_p` nucleus sampling when `temperature > 0.0`), stop on `stop_ids` (`<|endoftext|>` / `<|im_end|>`), decode incrementally (`clean_up_tokenization_spaces=False`, `.rstrip('\ufffd')` waiting across split multi-byte UTF-8 boundaries, matching the last-completing-token ownership rule in `align_slots`), predict the newly completed token's diacritic slots from `h_prev + _tok_feat(emb_next)`, emit the diacritized piece, and advance the KV cache with `emb_next + fda(diac_next, char_next)`.
3. **Optional right-context modes (for case endings without label leakage):**
   - **Prefix format (`encode_prefix_pair` + `diacritize_prefix`):** feed `[undiacritized prefix (plain=True)] + [sep_id] + [diacritized target]` to the causal model, with `diac_labels = -100` and `lm_labels = -100` on the prefix and separator (doubles token length to `2L + 1`). Because `Qwen/Qwen3-4B-Base` has `tok.sep_token_id is None`, `get_sep_id(tok)` defaults to `tok.eos_token_id` (`<|endoftext|>`, ID `151643`)—never `<|fim_sep|>` (not in Qwen3 vocab) or `<|im_end|>` (a chat token in `stop_ids`)—or pass a plain-text newline separator id.
   - **Bidirectional mode (`mode='bidirectional'` + `diacritize_bidirectional`):** pass a 4D non-causal padding mask `[B, 1, L, L]` (under `sdpa` or `eager` attention, not `flash_attention_2`, automatically wrapped in `_infer_autocast_ctx`), force all input diacritics to `UNK_IN` (`19` per real slot), and read `ctx = h_feat + _tok_feat(emb)` directly at `t`. Diacritization runs in a single parallel forward pass, requiring bidirectional Stage 2 fine-tuning to work reliably.

## 13. Validation checklist (all must pass before training)

Run `run_preflight_checks(tok, texts=...)` before loading the 4B model, and `check_real_model(model, tok)` (or `run_preflight_checks(tok, real_model=model)`) once `Qwen/Qwen3-4B-Base` is loaded:

1. **Alignment:** on `texts` (up to 10,000 corpus lines when provided, plus built-in split-byte checks), every non-whitespace surface character is owned by at most one token (all of them if `<= 16` non-space chars per token), no whitespace character is owned, and for split multi-byte characters the last-completing token owns the character (matching incremental `.rstrip('\ufffd')` decoding).
2. **Round trip:** rebuilding text from `surface` and `cls` returned by `factorize` preserves `(surface, cls)` and equals `unicodedata.normalize('NFC', text).replace(TATWEEL, '')` on lines without `OTHER` (up to mark order, e.g., shadda before vowel). Report lines containing `OTHER` separately.
3. **Mark coverage:** over the checked corpus, `0` Arabic combining marks remain in `surface`, and the share of `OTHER` slots among Arabic letters (`char_id >= 2`) is well below `1%`.
4. **Zero start (in `fp32` on a small `Qwen3Config`/`Qwen2Config` test model + consistency check on `Qwen/Qwen3-4B-Base`):**
   - On a small test model in `eval()` mode, `corrupt_p=0.0`, and `torch.float32`, verify `QwenFDA` `lm_loss` matches `self.lm(input_ids=..., attention_mask=..., labels=...).loss` within `1e-5` (never run `16.1 GB` `fp32` 4B weights on a 16 GB T4).
   - Via `check_real_model(model, tok)` on the loaded `Qwen/Qwen3-4B-Base` model (4-bit/`fp16`/`bf16`), verify `model.fda(diac_in, char_ids)` is identically `0.0` at step 0 and `lm_loss` matches the unmodified model under the same dtype/autocast.
5. **Gradients & freeze checks:**
   - Stage 1 (`freeze_base(True)`): after backward on a batch containing labeled diacritic tokens, every parameter in `self.lm` has `grad is None`, while `fda.mlp[2].weight`, `layer_weights`, `slot.weight`, and `head` have non-zero gradients.
   - Stage 2 (`freeze_base(False)`): verify `get_input_embeddings().weight.requires_grad` and `get_output_embeddings().weight.requires_grad` remain `False` and have `grad is None` after backward; verify `freeze_base(False)` raises `ValueError` on a quantized stub without PEFT (using a lightweight `nn.Module` stub rather than mutating `PreTrainedModel.is_loaded_in_4bit`).
6. **No leakage (MUST run with randomized non-zero `fda`, never zeros!):** randomize `m.fda.mlp[2].weight` and `bias` (`std=0.02`) first so `fda` output is non-zero, then in `eval()` mode (`corrupt_p=0.0`), modify `diac_in[:, t]` and assert:
   - In `mode='causal'`: `out['ctx'][:, t]` does not change (`allclose` within `1e-6`).
   - In `mode='bidirectional'`: `out['ctx']` across the entire sequence does not change (`allclose` within `1e-6`).
7. **Plain-text, label, partial dropout & corruption hygiene:** verify `encode(tok, line, plain=True)` sets all real `in_slots` to `UNK_IN` (`19`) and every label to `-100` while matching `in_slots` length and `char_ids` of `plain=False`; verify punctuation/digits (`char_id < 2`) receive `UNK_IN` and `-100` in `encode(..., plain=False)`; verify `tok_drop_p=0.5` drops only individual labeled tokens to `UNK_IN` while preserving `diac_labels` (tested via `fda` pre-hook); verify `corrupt_inputs(..., p=1.0)` leaves `plain=True` rows (`UNK_IN`), `OTHER_IN`, `char_ids < 2`, and `ا`/`آ`/`ى`/`ٱ` completely unchanged while modifying corruptible letters (`و`/`ي` allowed).
8. **KV-cache, chunked-loss, real `sep_id` norm, sampling & bidirectional autocast checks:** with non-zero randomized `fda`, verify `diacritize_causal` matches full-sequence `forward(..., mode='causal')` predictions token-for-token; verify `_chunked_lm_loss` matches unchunked `F.cross_entropy` within `1e-5` (and handles `lm_head` dtype mismatch); verify `mode='bidirectional'` runs cleanly under `autocast` and rejects `flash_attention_2`; verify `compute_der_wer` (including `كِتَابًا`/`هُدًى`); and in `check_real_model(model, tok)` on the loaded `Qwen/Qwen3-4B-Base`, verify `get_sep_id(tok)`'s embedding norm is comparable to the strided median vocab token norm (`0.1 * med < sep_norm < 10.0 * med`).
9. **Shapes:** assert `[B, L, S]` and `[B, L, d]` shapes inside `forward` (and `L > 0`).

## 14. Evaluation plan

1. **Metrics (`compute_der_wer`):**
   - Evaluate **only** Arabic letter slots (`char_id >= 2` and `gold_cls != OTHER`), grouped into contiguous Arabic words so punctuation and digits never dilute DER/WER.
   - Report both **DER** (share of Arabic letters whose predicted class differs from gold) and **WER** (share of Arabic words with at least one wrong letter):
     - **With case endings:** all evaluated Arabic letters in each word.
     - **Without case endings:** exclude the case-ending letter of each word — `w[-1]` normally, and **`w[-2]`** when `len(w) >= 2`, `surface[w[-1]] in ('ا', 'ى')`, `gold_cls[w[-1]] == 0`, and `gold_cls[w[-2]] in (6, 12)` (`tanwin fath` or `shadda + tanwin fath`, as in `كِتَابًا` and `هُدًى`). Words with zero remaining stem letters are excluded from without-case WER. *(Note: this keeps the trailing silent `ا`/`ى` in `stem_idx`; when comparing against CATT's `case_ending=False` script, note that CATT masks only `w[-1]`.)*
   - Report separately for **Hadith** and **Tashkeela** (the primary in-domain test sets). If an out-of-domain Quran test set is evaluated zero-shot, use a Standard Imlaei test set (Classical Uthmani Quran is out of scope until Uthmani mark classes are added).
2. **Baselines (same data & compute budget):**
   - (a) Plain LoRA/QLoRA fine-tuning on raw diacritized text with the original tokenizer and no factorization (prefix-to-target format).
   - (b) Same base model + diacritic head without FDA input embeddings (surface-only control).
   - (c) Full FDA model (`QwenFDA` — causal, prefix, and optionally bidirectional Stage 2), alongside your from-scratch encoder as reference.
3. **Perplexity drift:** measure next-token perplexity of the unmodified base model vs the fine-tuned FDA model on held-out undiacritized MSA/Arabic text to confirm no language-modeling forgetting.

Test hygiene: hold out all test splits before training, deduplicate overlaps between Hadith and Tashkeela, and use multiple seeds if budget permits.

## 15. Common errors to avoid

- Using `Qwen/Qwen3-4B` (instruct/thinking) instead of `Qwen/Qwen3-4B-Base`, or running `transformers < 4.51.0`.
- Calling `.cuda()` / `.to()` on a 4-bit quantized `QwenFDA` instance (crashes `bitsandbytes` with `ValueError`; pass `load_in_4bit=True` and let `QwenFDA.__init__` place quantized `self.lm` via `device_map` and sync `fda`/`slot`/`head`/`layer_weights` to `self.lm`'s device — call `.cuda()` only when `load_in_4bit=False`).
- Loading `Qwen/Qwen3-4B-Base` in `fp32` on a 16 GB T4 (OOM), unquantized `fp16` without checking for overflow, or unfreezing full 4B transformer blocks on L4/A100 (~44–65 GB AdamW state OOM — use LoRA/QLoRA for 4B Stage 2).
- Adding un-normalized `emb` (~0.02–0.05), `slot` (0.02), and `char` (0.02) directly to unit-scale `h_feat` (1.0) without `_tok_feat` / `F.layer_norm`, which starves the diacritic head of current-token and letter signal.
- Calling `freeze_base(True)` / `freeze_base(False)` without PEFT awareness (freezes LoRA or unfreezes base weights), or forgetting `enable_input_require_grads()` with gradient checkpointing + PEFT.
- Adding diacritics to the tokenizer vocabulary, resizing embeddings, or unfreezing `embed_tokens` / `lm_head` in Stage 2 (violates Rule 1).
- Tokenizing diacritized text instead of `surface`, or using "first token wins" in `align_slots` while decoding incrementally with `.rstrip('\ufffd')`.
- Applying orthographic normalization (alef unification `أ/إ/آ -> ا`, `ة -> ه`, `ى -> ي`) or `NFKC` before `factorize`. (Unicode `NFC` inside `factorize` is safe and required.)
- Building `mask_4d` in `emb.dtype` (`float32`) under `fp16`/`bf16` or 4-bit inference without autocast, or calling `mode='bidirectional'` with `flash_attention_2`.
- Passing empty/blank lines into `collate`, mixing 4-tuple and 5-tuple items in one batch, or sending all-`plain=True` batches in DDP without `find_unused_parameters=True`.
- Overloading input `1` (`none`) for `plain=True`/`drop_p`/`bidirectional` instead of `UNK_IN` (`19`), or training/evaluating diacritic labels on punctuation/digits (`char_id < 2`).

## 16. Reference implementation

```python
import contextlib
import unicodedata
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

FATHA, DAMMA, KASRA = chr(0x064E), chr(0x064F), chr(0x0650)
SUKUN, SHADDA = chr(0x0652), chr(0x0651)
TANW_F, TANW_D, TANW_K = chr(0x064B), chr(0x064C), chr(0x064D)
SUP_ALEF, TATWEEL = chr(0x0670), chr(0x0640)


def is_mark(ch):
    o = ord(ch)
    return (0x0610 <= o <= 0x061A or 0x064B <= o <= 0x065F or o == 0x0670
            or 0x06D6 <= o <= 0x06DC or 0x06DF <= o <= 0x06E4
            or o in (0x06E7, 0x06E8) or 0x06EA <= o <= 0x06ED)


COMBOS = [
    frozenset(),
    frozenset({FATHA}), frozenset({DAMMA}), frozenset({KASRA}),
    frozenset({SUKUN}), frozenset({SHADDA}),
    frozenset({TANW_F}), frozenset({TANW_D}), frozenset({TANW_K}),
    frozenset({SHADDA, FATHA}), frozenset({SHADDA, DAMMA}), frozenset({SHADDA, KASRA}),
    frozenset({SHADDA, TANW_F}), frozenset({SHADDA, TANW_D}), frozenset({SHADDA, TANW_K}),
    frozenset({SUP_ALEF}), frozenset({SHADDA, SUP_ALEF}),
]
COMBO2ID = {c: i for i, c in enumerate(COMBOS)}
ID2MARKS = [
    '',
    FATHA, DAMMA, KASRA,
    SUKUN, SHADDA,
    TANW_F, TANW_D, TANW_K,
    SHADDA + FATHA, SHADDA + DAMMA, SHADDA + KASRA,
    SHADDA + TANW_F, SHADDA + TANW_D, SHADDA + TANW_K,
    SUP_ALEF, SHADDA + SUP_ALEF,
]
N_CLS = len(COMBOS)          # 17 predicted classes, ids 0..16
OTHER = N_CLS                # factorize internal class 17, label -100
OTHER_IN = N_CLS + 1         # 18: unknown mark combination in diac_in
UNK_IN = N_CLS + 2           # 19: neutral/missing diacritic (plain, drop_p, bidirectional, non-Arabic)
N_IN = N_CLS + 3             # 20: 0=pad, 1..17=cls+1, 18=OTHER_IN, 19=UNK_IN
MAX_SLOTS = 16
CHARS = [chr(c) for c in range(0x0621, 0x064B)] + [chr(0x0671)]
CHAR2ID = {c: i + 2 for i, c in enumerate(CHARS)}   # 0 = pad/empty-owned, 1 = non-Arabic/unknown
N_CHARS = len(CHARS) + 2     # 45


def get_pad_id(tok):
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    return 0


def get_sep_id(tok):
    if getattr(tok, 'sep_token_id', None) is not None:
        return int(tok.sep_token_id)
    if getattr(tok, 'eos_token_id', None) is not None:
        return int(tok.eos_token_id)
    vocab = tok.get_vocab() if hasattr(tok, 'get_vocab') else {}
    if '<|endoftext|>' in vocab:
        return int(vocab['<|endoftext|>'])
    return get_pad_id(tok)


def get_stop_ids(tok, model=None):
    ids = set()
    for src in (getattr(tok, 'eos_token_id', None),
                getattr(getattr(getattr(model, 'lm', None), 'config', None), 'eos_token_id', None)):
        if isinstance(src, (list, tuple, set)):
            ids.update(int(x) for x in src if x is not None)
        elif src is not None:
            ids.add(int(src))
    vocab = tok.get_vocab() if hasattr(tok, 'get_vocab') else {}
    for cand in ('<|endoftext|>', '<|im_end|>'):
        if cand in vocab:
            ids.add(int(vocab[cand]))
    return ids


def _autocast_enabled(dev):
    if hasattr(torch, 'get_autocast_dtype'):
        return torch.is_autocast_enabled(dev)
    if dev == 'cuda':
        return torch.is_autocast_enabled()
    return dev == 'cpu' and torch.is_autocast_cpu_enabled()


def _active_compute_dtype(t):
    dev = t.device.type
    if not _autocast_enabled(dev):
        return t.dtype
    if hasattr(torch, 'get_autocast_dtype'):
        return torch.get_autocast_dtype(dev)
    return torch.get_autocast_gpu_dtype() if dev == 'cuda' else torch.get_autocast_cpu_dtype()


def factorize(text):
    text = unicodedata.normalize('NFC', text)
    surface, marks = [], []
    for ch in text:
        if ch == TATWEEL:
            continue
        if is_mark(ch):
            if surface:
                marks[-1].add(ch)
        else:
            surface.append(ch)
            marks.append(set())
    return ''.join(surface), [COMBO2ID.get(frozenset(m), OTHER) for m in marks]


def rebuild_text(surface, cls_ids):
    return ''.join(
        ch + (ID2MARKS[c] if 0 <= c < N_CLS else '')
        for ch, c in zip(surface, cls_ids)
    )


def align_slots(tok, surface, max_slots=MAX_SLOTS):
    enc = tok(surface, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    owner = [-1] * len(surface)
    for t, (a, b) in enumerate(offs):
        for c in range(a, b):
            if not surface[c].isspace():
                # Last-completing token wins so split UTF-8 letters match incremental decoding
                owner[c] = t
    token_chars = [[] for _ in range(len(offs))]
    for c, t in enumerate(owner):
        if t >= 0 and len(token_chars[t]) < max_slots:
            token_chars[t].append(c)
    return ids, token_chars


def encode(tok, text, max_slots=MAX_SLOTS, plain=False):
    surface, cls = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    in_slots, labels, chars = [], [], []
    for own in token_chars:
        if own:
            ch_ids = [CHAR2ID.get(surface[c], 1) for c in own]
            in_slots.append([
                UNK_IN if (plain or ch_id < 2) else cls[c] + 1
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


def encode_prefix_pair(tok, text, sep_id=None, max_slots=MAX_SLOTS):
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


def collate(batch, pad_id, max_slots=MAX_SLOTS):
    batch = [b for b in batch if len(b[0]) > 0]
    if not batch:
        raise ValueError('Empty batch after filtering blank examples.')
    arity = len(batch[0])
    if any(len(b) != arity for b in batch) or arity not in (4, 5):
        raise ValueError('Batch items must all be 4-tuples or all 5-tuples.')
    L, B = max(len(b[0]) for b in batch), len(batch)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn = torch.zeros(B, L, dtype=torch.long)
    diac_in = torch.zeros(B, L, max_slots, dtype=torch.long)
    char_ids = torch.zeros(B, L, max_slots, dtype=torch.long)
    diac_lab = torch.full((B, L, max_slots), -100, dtype=torch.long)
    has_lm_mask = (arity == 5)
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
                diac_lab[i, t, :len(lb[t])] = torch.tensor(lb[t], dtype=torch.long)
    out = dict(input_ids=input_ids, attention_mask=attn, diac_in=diac_in,
               char_ids=char_ids, diac_labels=diac_lab)
    if has_lm_mask:
        out['lm_labels'] = lm_labels
    return out


def _build_corrupt_table():
    # Shape [N_CHARS, N_IN, 4]: 4 plausible wrong input ids per (char_id, diac_in)
    base_alts = {
        1: [2, 3, 4, 5],       # none -> fatha, damma, kasra, sukun
        2: [3, 4, 5, 1],       # fatha -> damma, kasra, sukun, none
        3: [2, 4, 5, 1],       # damma -> fatha, kasra, sukun, none
        4: [2, 3, 5, 1],       # kasra -> fatha, damma, sukun, none
        5: [2, 3, 4, 1],       # sukun -> fatha, damma, kasra, none
        6: [10, 11, 12, 1],    # shadda -> sh+vowels, none
        7: [8, 9, 2, 1],       # tanwin_f -> other tanwins, fatha, none
        8: [7, 9, 3, 1],       # tanwin_d -> other tanwins, damma, none
        9: [7, 8, 4, 1],       # tanwin_k -> other tanwins, kasra, none
        10: [11, 12, 2, 6],    # sh+fatha
        11: [10, 12, 3, 6],    # sh+damma
        12: [10, 11, 4, 6],    # sh+kasra
        13: [14, 15, 7, 10],   # sh+tanwin_f
        14: [13, 15, 8, 11],   # sh+tanwin_d
        15: [13, 14, 9, 12],   # sh+tanwin_k
        16: [2, 1, 2, 1],      # sup_alef
        17: [10, 16, 6, 2],    # sh+sup_alef
    }
    table = torch.arange(N_IN).view(1, -1, 1).repeat(N_CHARS, 1, 4)
    no_corrupt = {chr(0x0627), chr(0x0622), chr(0x0649), chr(0x0671)}  # ا آ ى ٱ
    # Note: و (0x0648) and ي (0x064A) stay in std_consonants because they take short vowels/sukun/shadda as glides/consonants
    std_consonants = (
        {chr(c) for c in range(0x0628, 0x063B) if c != 0x0629}
        | {chr(c) for c in range(0x0641, 0x064B) if c != 0x0649}
        | {chr(0x0621), chr(0x0624), chr(0x0626)}
    )
    for ch, cid in CHAR2ID.items():
        if ch in no_corrupt:
            continue
        if ch == chr(0x0623):  # أ: fatha(2), damma(3), sukun(5), none(1)
            allowed = [1, 2, 3, 5]
            for d in range(1, N_CLS + 1):
                alts = [a for a in allowed if a != d][:4]
                while len(alts) < 4:
                    alts.append(alts[0])
                table[cid, d] = torch.tensor(alts)
        elif ch == chr(0x0625):  # إ: kasra(4), none(1)
            for d in range(1, N_CLS + 1):
                alt = 1 if d == 4 else 4
                table[cid, d] = torch.tensor([alt, alt, alt, alt])
        elif ch == chr(0x0629):  # ة: vowels + tanwins
            tm_alts = {
                1: [2, 3, 4, 7], 2: [3, 4, 7, 1], 3: [2, 4, 8, 1], 4: [2, 3, 9, 1],
                7: [8, 9, 2, 1], 8: [7, 9, 3, 1], 9: [7, 8, 4, 1],
            }
            for d, alts in tm_alts.items():
                table[cid, d] = torch.tensor(alts)
        elif ch in std_consonants:
            for d, alts in base_alts.items():
                table[cid, d] = torch.tensor(alts)
    return table


CORRUPT_TABLE = _build_corrupt_table()


def corrupt_inputs(diac_in, char_ids, diac_labels, p=0.1, table=None):
    if diac_labels is None or p <= 0:
        return diac_in
    eligible = (diac_labels != -100) & (char_ids >= 2) & (diac_in >= 1) & (diac_in <= N_CLS)
    tok_has_label = eligible.any(dim=-1, keepdim=True)
    tok_mask = (torch.rand(diac_in.shape[:2], device=diac_in.device).unsqueeze(-1) < p) & tok_has_label
    if table is None or table.device != diac_in.device:
        table = CORRUPT_TABLE.to(diac_in.device)
    choice = torch.randint(0, 4, diac_in.shape, device=diac_in.device)
    plausible = table[char_ids, diac_in, choice]
    return torch.where(eligible & tok_mask, plausible, diac_in)


class FDAEmbedding(nn.Module):
    def __init__(self, d, n_in=N_IN, n_chars=N_CHARS, slots=MAX_SLOTS):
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

    def forward(self, diac_ids, char_ids):
        B, L, S = diac_ids.shape
        b, t, s = (diac_ids != 0).nonzero(as_tuple=True)
        if b.numel() == 0:
            return self.mlp[2].weight.new_zeros(B, L, self.mlp[2].out_features, dtype=torch.float32)
        with torch.amp.autocast(device_type=diac_ids.device.type, enabled=False):
            e = torch.cat([self.diac(diac_ids[b, t, s]), self.pos(s),
                           self.char(char_ids[b, t, s])], dim=-1)
            h = self.mlp(e.float())
            out = h.new_zeros(B * L, h.shape[-1], dtype=torch.float32)
            out.index_add_(0, b * L + t, h)
        return out.view(B, L, -1)


class QwenFDA(nn.Module):
    def __init__(self, name='Qwen/Qwen3-4B-Base', diac_weight=1.0,
                 dtype=torch.bfloat16, load_in_4bit=False,
                 attn_implementation='sdpa', lm_chunk_size=512,
                 device_map=None, lm=None):
        super().__init__()
        if lm is None:
            import transformers
            from transformers import AutoModelForCausalLM
            ver = tuple(int(p) for p in transformers.__version__.split('.')[:2] if p.isdigit())
            dtype_key = 'dtype' if ver >= (4, 56) else 'torch_dtype'
            load_kwargs = {'attn_implementation': attn_implementation, dtype_key: dtype}
            if load_in_4bit:
                from transformers import BitsAndBytesConfig
                if device_map is None:
                    device_map = {'': torch.cuda.current_device()} if torch.cuda.is_available() else 'auto'
                load_kwargs['device_map'] = device_map
                load_kwargs['quantization_config'] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type='nf4',
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
            elif device_map is not None:
                load_kwargs['device_map'] = device_map
            self.lm = AutoModelForCausalLM.from_pretrained(name, **load_kwargs)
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
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                  nn.LayerNorm(d), nn.Linear(d, N_CLS))
        self.register_buffer('corrupt_table', CORRUPT_TABLE.clone(), persistent=False)
        self.diac_weight = diac_weight
        self.lm_chunk_size = lm_chunk_size
        lm_dev = next((p.device for p in self.lm.parameters() if p.device.type != 'meta'), None)
        if lm_dev is not None and lm_dev.type != 'cpu':
            self.layer_weights = nn.Parameter(self.layer_weights.detach().to(lm_dev))
            self.fda.to(lm_dev)
            self.slot.to(lm_dev)
            self.head.to(lm_dev)
            self.corrupt_table = self.corrupt_table.to(lm_dev)

    def _lm_parts(self):
        base = self.lm.get_base_model() if hasattr(self.lm, 'get_base_model') else self.lm
        backbone = getattr(base, 'model', None) or getattr(base, 'transformer')
        layers = getattr(backbone, 'layers', None) or getattr(backbone, 'h')
        lm_head = self.lm.get_output_embeddings() or getattr(base, 'lm_head')
        return backbone, layers, lm_head

    def freeze_base(self, freeze=True):
        is_peft = hasattr(self.lm, 'peft_config')
        is_quant = bool(getattr(self.lm, 'is_loaded_in_4bit', False)
                        or getattr(self.lm, 'is_loaded_in_8bit', False))
        if not freeze and not is_peft and (
            is_quant or any(not p.is_floating_point() for p in self.lm.parameters())
        ):
            raise ValueError(
                'Cannot unfreeze a 4-bit/8-bit quantized base model without PEFT LoRA; '
                'attach LoRA with get_peft_model(...) before calling freeze_base(False).'
            )
        for param_name, p in self.lm.named_parameters():
            if freeze:
                p.requires_grad = False
            elif is_peft:
                # Stage 2 with LoRA/QLoRA: keep base/4-bit weights frozen, train only float32 adapters
                is_lora = ('lora_' in param_name)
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
        if not freeze and getattr(self.lm, 'is_gradient_checkpointing', False):
            if hasattr(self.lm, 'enable_input_require_grads'):
                self.lm.enable_input_require_grads()

    def _tok_feat(self, emb):
        # Match unit scale of h_feat so frozen token identity (~0.02-0.05) is not drowned out
        with torch.amp.autocast(device_type=emb.device.type, enabled=False):
            return F.layer_norm(emb.float(), (emb.shape[-1],))

    def head_logits(self, ctx, slot_idx, char_idx):
        d = ctx.shape[-1]
        with torch.amp.autocast(device_type=ctx.device.type, enabled=False):
            z = (ctx.float()
                 + F.layer_norm(self.slot(slot_idx).float(), (d,))
                 + F.layer_norm(self.fda.char(char_idx).float(), (d,)))
            return self.head(z)

    def _run_backbone(self, inputs_embeds, attention_mask=None,
                      past_key_values=None, use_cache=False):
        backbone, layers, _ = self._lm_parts()
        if use_cache and past_key_values is None:
            try:
                from transformers.cache_utils import DynamicCache
                past_key_values = DynamicCache()
            except Exception:
                past_key_values = None
        captured = {}
        handles = []
        for idx in self.tap_indices:
            def _make_hook(i):
                def _hook(mod, inp, out):
                    captured[i] = out[0] if isinstance(out, tuple) else out
                return _hook
            handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
        try:
            bb_out = backbone(inputs_embeds=inputs_embeds,
                              attention_mask=attention_mask,
                              past_key_values=past_key_values,
                              use_cache=use_cache)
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

    def _chunked_lm_loss(self, last_hidden, lm_labels):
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
        def _chunk_ce(h_part, y_part):
            return F.cross_entropy(lm_head(h_part.to(lm_dtype)).float(), y_part, reduction='sum')
        for i in range(0, n_valid, self.lm_chunk_size):
            hc, yc = shift_h[i:i + self.lm_chunk_size], shift_y[i:i + self.lm_chunk_size]
            if need_ckpt:
                total = total + checkpoint(_chunk_ce, hc, yc, use_reentrant=False)
            else:
                total = total + _chunk_ce(hc, yc)
        return total / n_valid

    def forward(self, input_ids, attention_mask, diac_in, char_ids,
                diac_labels=None, lm_labels=None, corrupt_p=0.0, drop_p=0.0,
                tok_drop_p=0.0, mode='causal'):
        B, L = input_ids.shape
        assert L > 0, 'Sequence length L must be > 0 (filter blank lines before collate).'
        assert diac_in.shape == (B, L, MAX_SLOTS) and char_ids.shape == (B, L, MAX_SLOTS)
        emb = self.lm.get_input_embeddings()(input_ids)
        if mode == 'bidirectional':
            attn_impl = getattr(self.lm.config, '_attn_implementation', 'sdpa')
            if attn_impl == 'flash_attention_2':
                raise ValueError("mode='bidirectional' requires attn_implementation='sdpa' or 'eager'.")
            diac_in = torch.where(diac_in != 0, UNK_IN, 0)
            x = emb + self.fda(diac_in, char_ids).to(emb.dtype)
            qcfg = getattr(getattr(self.lm.config, 'quantization_config', None), 'bnb_4bit_compute_dtype', None)
            if (not _autocast_enabled(emb.device.type)
                    and emb.device.type == 'cuda' and isinstance(qcfg, torch.dtype)):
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
        elif mode == 'causal':
            if self.training:
                if corrupt_p > 0 and diac_labels is not None:
                    diac_in = corrupt_inputs(diac_in, char_ids, diac_labels, corrupt_p, self.corrupt_table)
                if drop_p > 0:
                    keep_seq = (torch.rand(B, 1, 1, device=diac_in.device) >= drop_p)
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
            raise ValueError(f'Unknown mode: {mode}')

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
        return dict(loss=loss, lm_loss=lm_loss, diac_loss=diac_loss,
                    diac_logits=logits, ctx=ctx)


@torch.no_grad()
def _predict_token_slots(model, ctx_t, char_row, n_real, max_slots=MAX_SLOTS):
    ar_slots = [s for s, ch in enumerate(char_row) if ch >= 2]
    diac_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=ctx_t.device)
    diac_t[0, 0, :n_real] = UNK_IN
    preds_map = {}
    if ar_slots:
        s_idx = torch.tensor(ar_slots, dtype=torch.long, device=ctx_t.device)
        c_idx = torch.tensor([char_row[s] for s in ar_slots], dtype=torch.long, device=ctx_t.device)
        logits = model.head_logits(ctx_t.expand(len(ar_slots), -1), s_idx, c_idx)
        preds = logits.argmax(dim=-1)
        diac_t[0, 0, s_idx] = preds + 1
        for s, p in zip(ar_slots, preds.tolist()):
            preds_map[s] = p
    return diac_t, preds_map


def _infer_autocast_ctx(model, device):
    if _autocast_enabled(device.type):
        return contextlib.nullcontext()
    qcfg = getattr(getattr(model.lm, 'config', None), 'quantization_config', None)
    q_dtype = getattr(qcfg, 'bnb_4bit_compute_dtype', None)
    if device.type == 'cuda' and isinstance(q_dtype, torch.dtype) and q_dtype != torch.float32:
        return torch.amp.autocast('cuda', dtype=q_dtype)
    lm_dtype = next((p.dtype for p in model.lm.parameters() if p.is_floating_point()), torch.float32)
    if device.type == 'cuda' and lm_dtype in (torch.float16, torch.bfloat16):
        return torch.amp.autocast('cuda', dtype=lm_dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def _decode_token_sequence(model, surface, ids, token_chars, h_prev, past, max_slots=MAX_SLOTS):
    device = next(model.parameters()).device
    L = len(ids)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    emb = model.lm.get_input_embeddings()(input_ids)
    out_cls = [0] * len(surface)
    for t, own in enumerate(token_chars):
        char_row = [CHAR2ID.get(surface[c], 1) for c in own] if own else [0]
        n_real = len(char_row)
        diac_t, preds_map = _predict_token_slots(
            model, h_prev + model._tok_feat(emb[:, t]), char_row, n_real, max_slots)
        for s, p in preds_map.items():
            out_cls[own[s]] = p
        if t + 1 < L:
            ch_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=device)
            ch_t[0, 0, :n_real] = torch.tensor(char_row, dtype=torch.long, device=device)
            x_t = emb[:, t:t + 1] + model.fda(diac_t, ch_t).to(emb.dtype)
            _, h_t, past = model._run_backbone(x_t, past_key_values=past, use_cache=True)
            h_prev = h_t[:, 0]
    return rebuild_text(surface, out_cls)


@torch.no_grad()
def diacritize_causal(model, tok, text, max_slots=MAX_SLOTS):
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
def diacritize_prefix(model, tok, text, sep_id=None, max_slots=MAX_SLOTS):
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
        get_pad_id(tok), max_slots=max_slots,
    )
    with _infer_autocast_ctx(model, device):
        pref_ids = pref_batch['input_ids'].to(device)
        pref_emb = model.lm.get_input_embeddings()(pref_ids)
        pref_x = pref_emb + model.fda(pref_batch['diac_in'].to(device), pref_batch['char_ids'].to(device)).to(pref_emb.dtype)
        _, h_pref, past = model._run_backbone(pref_x, use_cache=True)
        return _decode_token_sequence(model, surface, ids, token_chars, h_pref[:, -1], past, max_slots)


@torch.no_grad()
def diacritize_bidirectional(model, tok, text, max_slots=MAX_SLOTS):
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
        ctx = model(**batch, mode='bidirectional')['ctx']
        out_cls = [0] * len(surface)
        for t, own in enumerate(token_chars):
            char_row = [CHAR2ID.get(surface[c], 1) for c in own] if own else [0]
            _, preds_map = _predict_token_slots(
                model, ctx[:, t], char_row, len(char_row), max_slots)
            for s, p in preds_map.items():
                out_cls[own[s]] = p
    return rebuild_text(surface, out_cls)


@torch.no_grad()
def _sample_next_token(logits, temperature=0.0, top_p=1.0):
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    logits = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        probs = F.softmax(sorted_logits, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return int(sorted_idx.gather(-1, picked).item())
    return int(torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).item())


@torch.no_grad()
def generate_diacritized(model, tok, prompt, max_new_tokens=32, max_slots=MAX_SLOTS,
                         plain_prompt=False, stop_ids=None, temperature=0.0, top_p=1.0):
    model.eval()
    device = next(model.parameters()).device
    _, _, lm_head = model._lm_parts()
    lm_dtype = next((p.dtype for p in lm_head.parameters()), next(model.parameters()).dtype)
    p_ids, p_in, p_lab, p_ch = encode(tok, prompt, max_slots=max_slots, plain=plain_prompt)
    if not p_ids:
        cfg_bos = getattr(model.lm.config, 'bos_token_id', None)
        bos = (tok.bos_token_id if tok.bos_token_id is not None
               else (cfg_bos if cfg_bos is not None else get_pad_id(tok)))
        p_ids, p_in, p_lab, p_ch = [int(bos)], [[UNK_IN]], [[]], [[0]]
    batch = collate([(p_ids, p_in, p_lab, p_ch)], get_pad_id(tok), max_slots=max_slots)
    if stop_ids is None:
        stop_ids = get_stop_ids(tok, model)
    gen_ids, prev_clean, pieces = [], '', [prompt]
    with _infer_autocast_ctx(model, device):
        emb = model.lm.get_input_embeddings()(batch['input_ids'].to(device))
        x = emb + model.fda(batch['diac_in'].to(device), batch['char_ids'].to(device)).to(emb.dtype)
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
            ).rstrip('\ufffd')
            if len(curr_clean) > len(prev_clean):
                new_piece = curr_clean[len(prev_clean):]
                prev_clean = curr_clean
            else:
                new_piece = ''
            non_ws = [c for c in new_piece if not c.isspace()][:max_slots]
            char_row = [CHAR2ID.get(c, 1) for c in non_ws] if non_ws else [0]
            n_real = len(char_row)
            next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
            emb_next = model.lm.get_input_embeddings()(next_t)
            diac_t, preds_map = _predict_token_slots(
                model, h_prev + model._tok_feat(emb_next[:, 0]), char_row, n_real, max_slots)
            if new_piece:
                non_ws_idx, rebuilt = 0, []
                for ch in new_piece:
                    if not ch.isspace() and non_ws_idx < n_real:
                        c_pred = preds_map.get(non_ws_idx, 0)
                        rebuilt.append(ch + (ID2MARKS[c_pred] if 0 <= c_pred < N_CLS else ''))
                        non_ws_idx += 1
                    else:
                        rebuilt.append(ch)
                pieces.append(''.join(rebuilt))
            ch_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=device)
            ch_t[0, 0, :n_real] = torch.tensor(char_row, dtype=torch.long, device=device)
            x_next = emb_next + model.fda(diac_t, ch_t).to(emb_next.dtype)
            last_hidden, h_t, past = model._run_backbone(x_next, past_key_values=past, use_cache=True)
            h_prev = h_t[:, 0]
    return ''.join(pieces)


def compute_der_wer(pairs):
    tot_c = cor_c = tot_w = cor_w = 0
    tot_c_nc = cor_c_nc = tot_w_nc = cor_w_nc = 0
    for gold_text, pred_text in pairs:
        g_surf, g_cls = factorize(gold_text)
        p_surf, p_cls = factorize(pred_text)
        assert g_surf == p_surf, f'Surface mismatch: {g_surf!r} vs {p_surf!r}'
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
            if (len(w) >= 2 and g_surf[w[-1]] in ('ا', 'ى')
                    and g_cls[w[-1]] == 0 and g_cls[w[-2]] in (6, 12)):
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
        chars=tot_c, words=tot_w,
        chars_no_case=tot_c_nc, words_no_case=tot_w_nc,
    )


@torch.no_grad()
def check_real_model(model, tok):
    """Verifies Section 13 items 4 & 8 on the loaded Qwen/Qwen3-4B-Base model."""
    model.eval()
    device = next(model.parameters()).device
    emb_w = model.lm.get_input_embeddings().weight
    sep_id = get_sep_id(tok)
    sep_norm = emb_w[sep_id].float().norm().item()
    step = max(1, emb_w.size(0) // 4096)
    med_norm = emb_w[::step].float().norm(dim=-1).median().item()
    assert 0.1 * med_norm < sep_norm < 10.0 * med_norm, (
        f'Degenerate sep_id={sep_id} norm {sep_norm:.3f} vs vocab median {med_norm:.3f}'
    )
    batch = collate([encode(tok, 'كَتَبَ الْوَلَدُ كِتَابًا، ١٢.', plain=False)], get_pad_id(tok))
    batch = {k: v.to(device) for k, v in batch.items()}
    assert model.fda(batch['diac_in'], batch['char_ids']).abs().max().item() == 0.0
    lm_lab = batch['input_ids'].masked_fill(batch['attention_mask'] == 0, -100)
    with _infer_autocast_ctx(model, device):
        out0 = model(**batch, lm_labels=lm_lab, corrupt_p=0.0, mode='causal')
        base_out = model.lm(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=lm_lab,
        )
    diff = abs(out0['lm_loss'].item() - base_out.loss.item())
    assert diff < 5e-2, f'Real-model step-0 lm_loss mismatch: {diff}'


def run_preflight_checks(tok=None, texts=None, real_model=None):
    """Runs Section 13 checks 1-9 in fp32 on a small Qwen test config (plus real_model check if given)."""
    try:
        from transformers import Qwen3Config as _Cfg, Qwen3ForCausalLM as _LM
    except ImportError:
        from transformers import Qwen2Config as _Cfg, Qwen2ForCausalLM as _LM

    # Checks 1-3: Alignment, round-trip, mark coverage, split-UTF8 sync & DER/WER
    if tok is not None:
        sample_texts = list(texts[:10000]) if texts is not None else [
            'كَتَبَ الْوَلَدُ كِتَابًا، ١٢.',
            'ضَرَبَ الرَّجُلُ هُدًى',
            'أَإِؤُئِةٌ وَلَدٌ يَكْتُبُ آىٱ',
        ]
        ar_total = ar_other = 0
        for line in sample_texts:
            if not line.strip():
                continue
            surf, cls = factorize(line)
            assert not any(is_mark(c) for c in surf)
            ids, tchars = align_slots(tok, surf)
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
                norm = unicodedata.normalize('NFC', line).replace(TATWEEL, '')
                assert sorted(rebuilt) == sorted(norm)
        assert ar_other / max(ar_total, 1) < 0.01, f'OTHER rate too high: {ar_other}/{ar_total}'

        split_surf, _ = factorize('ضَرَبَ')
        s_ids, s_tchars = align_slots(tok, split_surf)
        dec_prev, inc_chars = '', []
        for k in range(len(s_ids)):
            dec_cur = tok.decode(
                s_ids[:k + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False
            ).rstrip('\ufffd')
            inc_chars.append([c for c in dec_cur[len(dec_prev):] if not c.isspace()])
            dec_prev = dec_cur
        assert [len(x) for x in inc_chars] == [len(x) for x in s_tchars]

    vocab_sz = len(tok) if tok is not None else 256
    cfg = _Cfg(
        vocab_size=vocab_sz, hidden_size=64, intermediate_size=128,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=True, _attn_implementation='sdpa',
    )
    m = QwenFDA(lm=_LM(cfg), dtype=torch.float32, lm_chunk_size=4)
    m.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    if tok is not None:
        sample = 'كَتَبَ الْوَلَدُ كِتَابًا، ١٢.'
        plain = 'كتب الولد كتابا، ١٢.'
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
        batch = dict(input_ids=ids_a, attention_mask=attn_a, diac_in=diac_a, char_ids=char_a, diac_labels=lab_a)

    # Check 7: corrupt_inputs & tok_drop_p hygiene
    corr = corrupt_inputs(batch['diac_in'], batch['char_ids'], batch['diac_labels'], p=1.0)
    assert torch.equal(corr[1:], batch['diac_in'][1:])
    assert torch.equal(corr[batch['char_ids'] < 2], batch['diac_in'][batch['char_ids'] < 2])
    for ch in ('ا', 'آ', 'ى', 'ٱ'):
        cid = CHAR2ID[ch]
        assert torch.equal(corr[batch['char_ids'] == cid], batch['diac_in'][batch['char_ids'] == cid])
    if tok is not None:
        wy_b = collate([encode(tok, 'وَلَدٌ يَكْتُبُ', plain=False)], get_pad_id(tok))
        wy_c = corrupt_inputs(wy_b['diac_in'], wy_b['char_ids'], wy_b['diac_labels'], p=1.0)
        assert not torch.equal(wy_c, wy_b['diac_in'])

    seen_in = []
    hook = m.fda.register_forward_pre_hook(lambda mod, args: seen_in.append(args[0].detach().clone()))
    m.train()
    with torch.random.fork_rng():
        torch.manual_seed(0)
        out_tokdrop = m(**batch, corrupt_p=0.0, drop_p=0.0, tok_drop_p=0.5, mode='causal')
    hook.remove()
    lbl0 = batch['diac_labels'][0] >= 0
    seen0 = seen_in[0][0][lbl0]
    assert (seen0 == UNK_IN).any() and ((seen0 >= 1) & (seen0 <= N_CLS)).any()
    assert (batch['diac_labels'][0][lbl0] >= 0).all() and torch.isfinite(out_tokdrop['diac_loss'])

    # Check 4: Zero-start in fp32 & chunked LM loss + lm_head dtype cast
    m.eval()
    with torch.no_grad():
        lm_lab = batch['input_ids'].masked_fill(batch['attention_mask'] == 0, -100)
        out0 = m(**batch, lm_labels=lm_lab, corrupt_p=0.0, mode='causal')
        base_out = m.lm(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], labels=lm_lab)
        assert abs(out0['lm_loss'].item() - base_out.loss.item()) < 1e-5
        x0 = m.lm.get_input_embeddings()(batch['input_ids'])
        lh0, _, _ = m._run_backbone(x0, attention_mask=batch['attention_mask'])
        ce_ref = F.cross_entropy(
            m.lm.lm_head(lh0[:, :-1]).reshape(-1, cfg.vocab_size).float(),
            lm_lab[:, 1:].reshape(-1), ignore_index=-100,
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

    # Check 5: Freeze checks (Stage 1, Stage 2, Rule 1, & non-mutating quantized stub guard)
    m.train()
    m.freeze_base(True)
    m(**batch, corrupt_p=0.1, drop_p=0.1, tok_drop_p=0.2)['loss'].backward()
    assert all(p.grad is None for p in m.lm.parameters())
    assert m.fda.mlp[2].weight.grad is not None and m.fda.mlp[2].weight.grad.abs().sum() > 0
    assert m.layer_weights.grad is not None and m.slot.weight.grad is not None
    m.zero_grad(set_to_none=True)

    m.freeze_base(False)
    assert not m.lm.get_input_embeddings().weight.requires_grad
    assert not m.lm.get_output_embeddings().weight.requires_grad
    m(**batch, corrupt_p=0.1, tok_drop_p=0.2)['loss'].backward()
    assert m.lm.get_input_embeddings().weight.grad is None
    assert m.lm.get_output_embeddings().weight.grad is None
    m.zero_grad(set_to_none=True)

    class _StubQuantLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg(
                vocab_size=32, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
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
        raise AssertionError('Expected ValueError for quantized freeze_base(False) without PEFT')
    except ValueError:
        pass
    q_m.lm.peft_config = {'default': None}
    q_m.lm.lora_A = nn.Linear(4, 4)
    q_m.freeze_base(False)
    assert q_m.lm.lora_A.weight.requires_grad and not q_m.lm.model.layers[0].weight.requires_grad

    # Randomize fda BEFORE Checks 6 & 8 so zero-init cannot mask leaks or KV mismatches
    with torch.no_grad():
        nn.init.normal_(m.fda.mlp[2].weight, std=0.02)
        nn.init.normal_(m.fda.mlp[2].bias, std=0.02)

    m.eval()
    with torch.no_grad():
        # Check 6: Non-trivial no-leakage (causal & bidirectional) + autocast + FA2 guard
        mod = {k: v.clone() for k, v in batch.items()}
        mod['diac_in'][:, 1] = torch.where(mod['diac_in'][:, 1] != 0, 5, 0)
        assert (m.fda(batch['diac_in'], batch['char_ids'])
                - m.fda(mod['diac_in'], mod['char_ids'])).abs().max() > 1e-4
        c_orig = m(**batch)['ctx']
        c_mod = m(**mod)['ctx']
        assert torch.allclose(c_orig[:, 1], c_mod[:, 1], atol=1e-6)
        assert not torch.allclose(c_orig[:, 2], c_mod[:, 2], atol=1e-6)
        assert torch.allclose(m(**batch, mode='bidirectional')['ctx'],
                              m(**mod, mode='bidirectional')['ctx'], atol=1e-6)
        dev_type = batch['input_ids'].device.type
        ac_dtype = torch.float16 if dev_type == 'cuda' else torch.bfloat16
        with torch.amp.autocast(dev_type, dtype=ac_dtype):
            assert torch.isfinite(m(**batch, mode='bidirectional')['ctx']).all()
        orig_attn = m.lm.config._attn_implementation
        m.lm.config._attn_implementation = 'flash_attention_2'
        try:
            m(**batch, mode='bidirectional')
            raise AssertionError('Expected ValueError under flash_attention_2')
        except ValueError:
            pass
        finally:
            m.lm.config._attn_implementation = orig_attn

        # Check 8: KV equivalence (with non-zero fda), prefix, bidir, generate, DER/WER
        if tok is not None:
            txt = 'كَتَبَ الْوَلَدُ كِتَابًا، ١٢.'
            surf, _ = factorize(txt)
            pred_kv = diacritize_causal(m, tok, surf)
            b_pred = collate([encode(tok, pred_kv, plain=False)], get_pad_id(tok))
            ctx_full = m(**b_pred, corrupt_p=0.0, mode='causal')['ctx']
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
            gen = generate_diacritized(m, tok, 'كتب ', max_new_tokens=4, temperature=0.8, top_p=0.9)
            assert isinstance(gen, str) and len(gen) >= len('كتب ')
            m_ex = compute_der_wer([(txt, txt)])
            m_nc = compute_der_wer([('كِتَابًا', 'كِتَابَا'), ('هُدًى', 'هُدَى')])
            assert m_ex['der'] == 0.0 and m_nc['der'] > 0.0 and m_nc['der_no_case'] == 0.0

    if real_model is not None:
        check_real_model(real_model, tok)
```

Usage (`Qwen/Qwen3-4B-Base` on a 16 GB Colab T4 with 4-bit QLoRA, requiring `transformers >= 4.51.0`):

```python
from transformers import AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = 'Qwen/Qwen3-4B-Base'
tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
pad_id = get_pad_id(tok)

diac_lines = [l.strip() for l in open('diacritized.txt', encoding='utf-8') if l.strip()]
plain_lines = [l.strip() for l in open('plain_arabic.txt', encoding='utf-8') if l.strip()]
run_preflight_checks(tok, texts=diac_lines[:10000])  # Checks 1-9 before loading 4B

diac_data = [item for s in diac_lines if (item := encode(tok, s, plain=False))[0]]
plain_data = [item for s in plain_lines if (item := encode(tok, s, plain=True))[0]]

# On T4 (16 GB): load 4-bit NF4 with device_map (never call .cuda() on a 4-bit model!)
# On L4/A100: model = QwenFDA(MODEL_ID, dtype=torch.bfloat16, load_in_4bit=False).cuda()
model = QwenFDA(MODEL_ID, dtype=torch.float16, load_in_4bit=True, attn_implementation='sdpa')
check_real_model(model, tok)  # Verify step-0 fda=0, lm_loss parity & <|endoftext|> norm vs vocab median
model.lm = prepare_model_for_kbit_training(model.lm, use_gradient_checkpointing=True)
model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.lm.enable_input_require_grads()

# Stage 1: train only fda, slot, head, layer_weights (measure tokens/s over first 100 steps)
model.freeze_base(True)
scaler = torch.amp.GradScaler('cuda')
opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01)
batch = collate(diac_data[:2] + plain_data[:2], pad_id)  # ~30-50% plain share on T4
batch = {k: v.cuda() for k, v in batch.items()}
with torch.amp.autocast('cuda', dtype=torch.float16):
    out = model(**batch, corrupt_p=0.1, drop_p=0.1, tok_drop_p=0.15)
scaler.scale(out['loss']).backward()
scaler.step(opt1)
scaler.update()
opt1.zero_grad(set_to_none=True)

# Stage 2: attach LoRA and unfreeze only float32 LoRA adapters (embeddings & lm_head stay frozen)
lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
)
model.lm = get_peft_model(model.lm, lora_cfg)
model.freeze_base(False)
assert not model.lm.get_input_embeddings().weight.requires_grad
assert not model.lm.get_output_embeddings().weight.requires_grad
assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

# Inference & evaluation
pred = diacritize_causal(model, tok, 'كتب الولد كتابا، ١٢.')
metrics = compute_der_wer([('كَتَبَ الْوَلَدُ كِتَابًا، ١٢.', pred)])
```

## 17. Optional variant: concat-projection fusion

If you prefer the paper's concat-projection form, use `x = W · [emb ; diac_vec]` with `W` of shape `[d, 2d]` initialized as `[I | 0]` (identity on the first half, zeros on the second), no `LayerNorm` after it, and keep the rest of the pipeline unchanged. At step 0 it is identical to the residual version, so the fp32 zero-start check in section 13 must still pass.

## 18. Appendix: design questions and answers

### 18.1 Residual add or concat-projection?

Use the residual add. At initialization both are an exact no-op, but the residual version is simpler, has fewer ways to go wrong, and its non-linear MLP gives the diacritics more room to interact with the token. The concat-projection form with `W = [I | 0]` is only worth it if you want to keep the paper's name and structure (section 17).

### 18.2 Is a dataset needed?

Yes. The diacritic table, the letter table, the position table, the MLP, layer mix, and the head start untrained, so this is fine-tuning, and it needs diacritized text such as Hadith and Tashkeela (Quran training is currently excluded).

- **Size to aim for by GPU budget:** on a **T4**, Stage 1 still backpropagates through all 36 layers of `Qwen/Qwen3-4B-Base`; start with **1 to 3 million words** of diacritized text (~2 to 6 million tokens), measure real tokens/sec over the first 100 steps (prototyping on `Qwen/Qwen3-0.6B-Base` or `Qwen/Qwen3-1.7B-Base` first), and scale up to **5 to 20 million words** (~10 to 40 million tokens) on L4/A100 or longer multi-checkpoint runs.
- **Cleaning:** filter out partially diacritized lines in Tashkeela, or ignore their labels. Noisy labels hurt more than a smaller dataset does.
- **Test sets:** hold out the test data before training and remove any overlap between Tashkeela and Hadith.
- **Mix:** keep **30 to 50 percent** ordinary undiacritized Arabic (`encode(..., plain=True)`) in the T4/L4 training mix (raise toward 50–70% only if compute allows). This preserves LM fluency without bloating total epoch tokens 4–5x, since `lm_loss` already trains on the surface of diacritized lines while `drop_p` and `tok_drop_p` feed `UNK_IN` (`19`).

### 18.3 How does the model get case endings right?

The model does not learn grammar rules explicitly. It learns statistical patterns of which ending follows which context, from the diacritized data. A correct case ending depends on the role of the word in the sentence, which often depends on the words after it. The causal design sees only the left context, which caps accuracy on these endings. Section 12 gives two leak-free ways to give the model the right context: the prefix format (`encode_prefix_pair` / `diacritize_prefix`) and bidirectional attention with neutral input diacritics (`mode='bidirectional'` / `diacritize_bidirectional`). Report accuracy with and without case endings (section 14, handling `tanwin fath` before final bare `ا`/`ى`), so that you can see how well the model handles them.

### 18.4 What can the model do?

- Undiacritized input, diacritized output: yes, this is the main task. Section 12 describes and section 16 implements `diacritize_causal` (primary) alongside optional `diacritize_prefix` and `diacritize_bidirectional`.
- Correcting wrong diacritics: strip the diacritics (`factorize` then `plain=True`), re-predict them, and flag differences. `corrupt_inputs` (`corrupt_p=0.1`) also trains the model to resist its own exposure-bias mistakes during autoregressive decoding.
- Partially diacritized text: because `UNK_IN` (`19`) is separate from explicit `none` (`1`) and `tok_drop_p` trains token-level mixed sequences, missing marks can be fed as `19` while known marks are fed as `1..17`.

### 18.5 Can `Qwen/Qwen3-4B-Base` be trained on a free Colab T4?

Yes, with **4-bit QLoRA**, gradient checkpointing (`use_reentrant=False`), and chunked LM loss, keeping throughput limits in mind:

- **Memory:** 4-bit NF4 base weights take ~2.5–3 GB, `fda` + `slot` + `head` (~33.1M params in `fp32`) + LoRA + AdamW states take ~0.8–1.0 GB, leaving comfortable room on a 16 GB T4 for sequences of 256–512 tokens with micro-batches of 2–4 and `lm_chunk_size=256..512`.
- **Stage 1 speed:** even though `self.lm` is frozen in Stage 1, `fda` enters at layer 0, so backward still runs through all 36 layers of `4B-Base`. Measure T4 tokens/sec over the first 100 steps on `Qwen/Qwen3-0.6B-Base` or `1.7B-Base` first, keep plain-text share around 30–50% (1–3M diacritized words initially), and scale data/epochs to measured throughput.
- **Precision:** Never load `Qwen/Qwen3-4B-Base` in `fp32` on a T4 (~16.1 GB weights alone), and watch `fp16` stability on steps 0–300 because Qwen3 was pretrained in `bfloat16`. If you have access to an L4 or A100, run `dtype=torch.bfloat16` + LoRA without `bitsandbytes` or `GradScaler` for faster, overflow-free training.
- **Checkpointing:** Free Colab sessions disconnect, so save checkpoints to Google Drive often.

### 18.6 Why LoRA / QLoRA, and what stays frozen?

The token embedding table and `lm_head` stay frozen in **every** stage (Rule 1). The diacritic table, letter table, position table, MLP, layer mix, slot table, and diacritic head are trained in `float32`. LoRA adds small low-rank matrices (`r=8..16`) inside the transformer layers without touching embeddings or `lm_head`. For `Qwen/Qwen3-4B-Base`, use **LoRA/QLoRA only** in Stage 2 (unfreezing all ~3.6B block weights requires ~44–65 GB in AdamW optimizer states alone, exceeding L4 24 GB and A100 40 GB; reserve un-PEFT `freeze_base(False)` for `0.6B`/`1.7B` experiments or multi-GPU setups).

Recommended order: run Stage 1 first (`freeze_base(True)`) and measure DER/WER. Then attach LoRA and run Stage 2 (`freeze_base(False)`) and compare both on the same held-out set.

### 18.7 What are the lookup tables for?

| Table | Rows | Answers |
|---|---|---|
| Token embedding (the model's own, frozen) | `151,936` (`Qwen/Qwen3-4B-Base`) | Which token is this? |
| Diacritic embedding | `20` (pad, `none`, 16 marks, `OTHER_IN`, `UNK_IN`) | Which diacritic is this (or is it missing/unknown)? |
| Position embedding | `16` | Which letter inside the token carries it? |
| Letter embedding (shared with head) | `45` | Which character sits in the slot? |

The position table encodes slot offset inside a token (sentence token positions are handled by RoPE). For each non-padding slot `(b, t, s)`, `FDAEmbedding` computes `mlp([diac, pos, char])` and sums across slots of token `t`. At step 0 the final linear layer of `mlp` is zero, so `fda` outputs exact zeros and starts preserving the pretrained LM distribution identically. When building `ctx` and calling `head_logits`, `_tok_feat(emb)`, `slot`, and `char` are each normalized with parameter-free `F.layer_norm(..., (d,))` so they match `h_feat`'s unit scale.

### 18.8 Review log (`v1 -> v2 -> v3 -> v4 -> v4.1 (_v3.md)`)

| Version | Key Fixes |
|---|---|
| `v1 -> v2` | Letter embedding in `FDAEmbedding` & head; neutral bidirectional input; `OTHER` (`-100`) & full combining marks; sparse slot indexing; evaluation plan; whitespace skipped; `corrupt_inputs`; `fp16` + `GradScaler` |
| `v2 -> v3` | Constrained `corrupt_inputs` (`CORRUPT_TABLE`); `encode(..., plain=True)` & `drop_p`; `NFC` in `factorize`; `char_id < 2` label masking & `tanwin fath` DER/WER rule; Stage 2 `freeze_base(False)` Rule 1; `_run_backbone` + `_chunked_lm_loss`; 3-depth layer hooks + softmax mix; `fp32` zero-start & inference helpers |
| `v3 -> v4` | Switched default model to `Qwen/Qwen3-4B-Base` (`d=2560`, 36 layers, `transformers >= 4.51.0`) with T4 4-bit QLoRA + `bfloat16` path; passed explicit `dtype` in 4-bit loading + cast `lm_head` inputs in `_chunked_lm_loss` & `generate_diacritized`; PEFT-safe `freeze_base` & quantized-without-PEFT guard + `enable_input_require_grads()`; separated `UNK_IN` (`19`) from `none` (`1`) + added `tok_drop_p` for partial diacritics; aligned `align_slots` (last-completing token) with `generate_diacritized` UTF-8 decoding + added `temperature`/`top_p` sampling; autocast-safe `mask_4d` dtype + FA2 guard; `get_sep_id` uses `<|endoftext|>`, added `run_preflight_checks`, blank-line filtering, `CORRUPT_TABLE` buffer |
| `v4 -> v4.1 (_v3.md)` | Added `_tok_feat(emb)` and `F.layer_norm` on `slot` & `char` in `head_logits` to fix ~30–50x context scale mismatch; added `device_map` + new-module device sync in `QwenFDA.__init__` (removing invalid `.cuda()` on 4-bit models), `lora_` `float32` promotion in `freeze_base(False)` for `GradScaler`, and explicit `bos_token_id=0` handling in `generate_diacritized`; completed `run_preflight_checks` across all Section 13 checks (randomized non-zero `fda` before Checks 6 & 8, KV-cache equivalence, chunked CE & `lm_head` dtype test, alignment/round-trip/mark-coverage/`corrupt_inputs`/`tok_drop_p`, safe `_StubQuantLM` guard) + `check_real_model` for real vocab median `sep_id` norm check; wrapped inference helpers in `_infer_autocast_ctx` for 4-bit SDPA safety; updated Stage 2 to LoRA-only for 4B and plain share to 30–50% (~1–3M words on T4) |

