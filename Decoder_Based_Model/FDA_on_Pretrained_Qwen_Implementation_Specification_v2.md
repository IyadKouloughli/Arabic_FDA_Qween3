# FDA on a Pretrained Decoder (Qwen): Implementation Specification

Version 3 (updated from v2 after review and verification). Audience: an AI or engineer who must implement this exactly, without asking questions.

## 0. Changes since version 2 (and verification status)

Version 2 was reviewed for remaining implementation bugs, memory bottlenecks, and train/inference mismatches. This updated specification resolves all eight issues found, while **intentionally deferring Classical Uthmani Quran support** because the model will not be trained on Quran data right now:

1. **`corrupt_inputs` safety and plausibility (Section 9 & 16):** corruption now targets **only labeled Arabic letter slots** (`diac_labels != -100` and `char_ids >= 2`) instead of every valid slot. Plain-text lines (70–80% of the mix), punctuation, digits, and `OTHER` slots are never touched. Wrong marks are sampled from a linguistically constrained table (`CORRUPT_TABLE`): consonants swap between plausible neighbor classes (short vowels/sukun/none, shadda variants, tanwin variants), `أ` only confuses `{none, fatha, damma, sukun}`, `إ` only confuses `{none, kasra}`, `ة` only confuses vowels/tanwin, and `ا`, `آ`, `ى`, `ٱ` are never corrupted.
2. **Unambiguous plain-text format & `encode(..., plain=True)` (Sections 6, 7, 11 & 16):** `encode` now takes `plain=False`. With `plain=True`, it keeps the exact same per-letter neutral slots (`1` for every owned letter) and per-letter `char_ids` as an undiacritized inference prompt, while setting all `diac_labels` to `-100`. Section 11's sequence-level diacritic dropout (`drop_p`) also replaces all non-zero slots with `1` (`torch.where((diac_in != 0) & (~keep_seq), 1, diac_in)`) instead of collapsing a token to a single `[1]` slot.
3. **Unicode NFC composition & corrected normalization rule (Sections 4, 5 & 15; Quran deferred):** `factorize` now applies `unicodedata.normalize('NFC', text)` before walking characters so canonically decomposed `ا + U+0653` (`آ`), `ا + U+0654` (`أ`), `ا + U+0655` (`إ`), `و + U+0654` (`ؤ`), and `ي + U+0654` (`ئ`) compose cleanly. The false claim that normalization breaks offsets is corrected: offsets are computed on the `surface` string produced by `factorize`, so NFC never shifts offsets (what remains forbidden is orthographic normalization such as alef/hamza unification or `ة -> ه`, and `NFKC`). **Classical Uthmani Quran extensions (`U+06E1` sukun, `vowel + U+0670` classes) are intentionally NOT implemented** because Quran data is excluded from training; any Uthmani-specific combinations remain safely mapped to `OTHER` (`-100`). Note on Tashkeela: scanning the local Tashkeela corpus shows no standalone Mushaf file — Quranic verses quoted inside its classical Shamela books are written in Standard Imlaei script (`0` occurrences of `U+06E1` or `U+0653` across the 400 raw files, and only `106` occurrences of `U+0670` and `10` of `U+0671`).
4. **DER/WER hygiene & `tanwin fath` case-ending rule (Sections 6, 14 & 16):** `encode` now sets `diac_labels = -100` whenever `char_id < 2`, so punctuation and digits never receive class `0` labels. `compute_der_wer` evaluates only Arabic letter slots (`char_id >= 2` and `gold_cls != OTHER`) grouped into Arabic words. For without-case-ending metrics, if a word ends in bare `ا` or `ى` (gold class `0`) preceded by `tanwin fath` or `shadda + tanwin fath` (classes `6` or `12`, e.g., `كِتَابًا` or `هُدًى`), the case-ending position is the penultimate letter (`w[-2]`), not the trailing silent `ا`/`ى`.
5. **Stage 2 obeys Rule 1 (Sections 11 & 16):** `freeze_base(False)` unfreezes transformer blocks while keeping both `get_input_embeddings()` and `get_output_embeddings()` (`lm_head`) frozen (`requires_grad = False`) in every stage.
6. **T4 memory optimization (Sections 9, 11 & 16):** removed `output_hidden_states=True` and full `[B, L, V]` fp32 logit materialization. `QwenFDA` calls the backbone directly via `_run_backbone` and computes `lm_loss` through `_chunked_lm_loss` using `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` over shifted non-padding positions only (default `lm_chunk_size=512`), matching the Hugging Face `CrossEntropyLoss` to `< 1e-6`. Also clarifies `autocast(..., enabled=False)` around the float32 FDA/head modules and `GradScaler` parameter dtype rules.
7. **Intermediate layer features for the diacritic head (Sections 9 & 16):** instead of relying solely on the final LM layer, `_run_backbone` attaches lightweight forward hooks to tap two intermediate layers (~1/3 and ~2/3 depth, e.g., layers `7` and `15` of `24` in Qwen2.5-0.5B) alongside `last_hidden_state`, standardizes each with parameter-free `F.layer_norm`, and combines them with a learned 3-weight softmax mix (`self.layer_weights`). Works with both gradient checkpointing (`use_reentrant=False`) and KV-cache inference.
8. **Fp32 zero-start check, coded inference, prefix format, and bidirectional mode (Sections 12, 13 & 16):** Section 13 specifies running the zero-start `1e-5` check in `torch.float32` (`eval()` mode). Section 16 now includes full reference implementations for `diacritize_causal` (KV-cached `O(L)` loop), `generate_diacritized`, `encode_prefix_pair` + `diacritize_prefix`, and `mode='bidirectional'` + `diacritize_bidirectional`.

Verification status: all reference functions (`factorize`, `encode`, `collate`, `corrupt_inputs`, `FDAEmbedding`, `QwenFDA` causal and bidirectional forward/backward with gradient checkpointing, `_chunked_lm_loss`, KV-cache equivalence, all inference helpers, and `compute_der_wer`) were executed and verified on CPU (`torch 2.2.0`, `transformers 4.45.0`) using a 6-layer `Qwen2ForCausalLM` test model and a byte-level BPE fast tokenizer. `factorize` was also verified on 5,000-line samples of local Tashkeela (`0.0019%` `OTHER`, `0` leftover marks) and Hadith (`0.0005%` `OTHER`, `0` leftover marks). T4 GPU throughput and fp16 stability over long runs remain hardware-dependent and should be measured in the first 100–300 steps on a T4.

## 1. Purpose and rules for the implementer

Goal: make a pretrained decoder-only language model (example: Qwen2.5-0.5B) aware of Arabic diacritics, without changing its tokenizer, vocabulary, layers or output head.

Hard rules:

1. Never resize, replace, or train the original token embedding table or the `lm_head`. Keep both frozen in every stage.
2. The new modules must start as an exact no-op: at step 0 (verified in `float32`, `eval()` mode) the language-model loss must equal the loss of the unmodified base model within `1e-5`.
3. Follow the tensor shapes in this document exactly.
4. Run every check in section 13 before any training.
5. Use the same `factorize`, `align_slots`, and `encode` functions at training time and at inference time.

## 2. The idea in plain words

A diacritized Arabic text contains two kinds of information: the letters, and the diacritics (short vowels, shadda, sukun, tanwin). The pretrained model knows letters and words very well, but it was trained mostly on text without diacritics. So we split every text into two streams:

- Surface stream: the letters only, with all diacritics removed. This is given to the original tokenizer and the original embedding table, exactly as the model expects.
- Diacritic stream: for every letter, one class out of 17 describing its diacritics (for example fatha, or shadda plus kasra, or none).

Example: the word كَتَبَ is split into the surface كتب and the diacritic classes [fatha, fatha, fatha].

The original tokenizer turns the surface into tokens. Each token owns some characters, so it also owns those characters’ diacritic classes. For each token we build one extra vector from its diacritics and add it to the normal token embedding. The extra vector starts at zero, so the model begins as the original pretrained model and slowly learns to use the diacritics.

No new tokens are added to the vocabulary. The diacritics have their own tiny lookup tables that are used only on the input side.

## 3. Notation

- `B`: batch size. `L`: number of tokens in a sequence. `d`: hidden size of the model (896 for Qwen2.5-0.5B).
- `S = 16`: maximum number of diacritic slots per token (one slot per owned non-space character, capped at 16).
- `C = 17`: number of predicted diacritic classes (ids 0 to 16).
- Input diacritic ids (`diac_in`, shape `[B, L, S]`): `0` means padding slot, `1` to `17` means class id plus `1`, and `18` means `OTHER` (an unknown mark combination).
- Diacritic labels (`diac_labels`, shape `[B, L, S]`): class id `0` to `16` for Arabic letters (`char_ids >= 2`), and `-100` means ignore (padding slots, `OTHER`, plain-text lines, and non-Arabic characters with `char_ids < 2`).
- Character ids (`char_ids`, shape `[B, L, S]`): the surface character in each slot. `0` means padding, `1` means a character that is not in the Arabic letter table (punctuation, digits, Latin, unknown), `2` and above are the Arabic letters (45 ids in total: `0..44`).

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

Every Arabic combining mark is removed from the surface text, so no stray sign is left among the letters. These are the code points U+0610 to U+061A, U+064B to U+065F, U+0670, U+06D6 to U+06DC, U+06DF to U+06E4, U+06E7, U+06E8 and U+06EA to U+06ED. The tatweel U+0640 is also removed. Marks on one letter are looked up as a set, so their order in the source does not matter. The superscript alef U+0670 has its own two classes (15 and 16).

Unknown combinations (for example Quranic small signs, U+06E1, or vowel plus U+0670) are not mapped to class 0, because that would create a false “no diacritic” label. They get the input-only class `OTHER` (class id `17` inside `factorize`, input id `18`), and their label is `-100`, so the loss ignores them. **Classical Uthmani Quran extensions (`U+06E1` sukun, `vowel + U+0670` classes) are intentionally not implemented here** because the model is not trained on Quran data (hadith + Tashkeela + plain Arabic only); if Quran training is added later, map `U+06E1` to sukun or replace the single class head with three small heads (vowel/tanwin, shadda, superscript alef).

## 5. Step A: factorize the text

Input: one string (diacritized or plain). Output: the `surface` string and a list of class ids with exactly one entry per surface character (spaces and punctuation included, with class `0`).

Algorithm:

1. Apply Unicode `NFC` normalization first (`unicodedata.normalize("NFC", text)`). This composes canonically decomposed hamza and maddah sequences (`ا + U+0653 -> آ`, `ا + U+0654 -> أ`, `ا + U+0655 -> إ`, `و + U+0654 -> ؤ`, `ي + U+0654 -> ئ`) regardless of mark order so they stay base letters instead of losing their hamza/maddah into `OTHER`.
2. Walk through the characters. If the character is the tatweel (`U+0640`), skip it. If the character is a combining mark (section 4), add it to the mark set of the previous surface character (ignore it if there is no previous character). Otherwise append it to `surface` and start an empty mark set.
3. Convert each mark set to its class id using the table in section 4, with `OTHER` (`17`) for unknown combinations.

Important distinction on normalization: **Unicode `NFC` is safe and required** because tokenization and offset mapping (section 6) run on the `surface` string returned by `factorize`, so `NFC` never shifts token offsets. By contrast, **do not apply orthographic normalization** (no alef unification `أ/إ/آ -> ا`, no `ة -> ه`, no `ى -> ي`) and **do not apply `NFKC`**, because those change Arabic orthography and compatibility forms.

## 6. Step B: tokenize the surface and align the diacritics

1. Load the original fast tokenizer of the model (it must support `return_offsets_mapping=True`).
2. Tokenize the `surface` string only, with `add_special_tokens=False` and `return_offsets_mapping=True`. Never tokenize the diacritized text.
3. For each token with character range `(a, b)` in `surface`, the token owns the characters in `[a, b)` that no earlier token already owns, skipping whitespace characters (`align_slots`). The first condition matters because Qwen uses byte-level BPE, where one 2-byte Arabic letter can be split over two tokens: the first token that touches the letter owns it. The second condition ensures slot 0 is always a non-space character, never a leading space.
4. Let `own` be the token's owned character indices, truncated to `max_slots` (`16`). Let `ch_ids = [CHAR2ID.get(surface[c], 1) for c in own]`.
   - When `plain=False` (diacritized text):
     - `in_slots`: `[cls[c] + 1 for c in own]` (`18` for `OTHER`).
     - `labels`: `[-100 if (cls[c] == OTHER or ch_id < 2) else cls[c] for c, ch_id in zip(own, ch_ids)]`. Setting `-100` when `ch_id < 2` prevents punctuation, digits, and Latin characters from receiving class `0` labels.
   - When `plain=True` (undiacritized training text and undiacritized inference prompts):
     - `in_slots`: `[1] * len(own)` (neutral per-letter slots).
     - `labels`: `[-100] * len(own)` (all labels ignored).
   - In both modes, `chars` is `ch_ids` (per-letter character ids).
5. If a token owns no non-space character (for example a pure-whitespace or separator token), its `in_slots` are `[1]`, its `chars` are `[0]`, and its `labels` are `[]` (no loss).

Use the same `factorize`, `align_slots`, and `encode` functions at training time (`plain=False` for diacritized corpora, `plain=True` for plain Arabic) and at inference time (`plain=True` for undiacritized prompts).

Example with the surface `كتب` owned entirely by one token:
- `plain=False` on `كَتَبَ`: `in_slots = [2, 2, 2]`, `labels = [1, 1, 1]`, `chars = [CHAR2ID['ك'], CHAR2ID['ت'], CHAR2ID['ب']]`.
- `plain=True` on `كتب`: `in_slots = [1, 1, 1]`, `labels = [-100, -100, -100]`, `chars = [CHAR2ID['ك'], CHAR2ID['ت'], CHAR2ID['ب']]`.

## 7. Step C: build padded tensors

For a batch of encoded examples build:

- `input_ids` `[B, L]`: padded with the tokenizer pad id (use `0` if there is none).
- `attention_mask` `[B, L]`: `1` for real tokens, `0` for padding.
- `diac_in` `[B, L, S]`: zeros, filled with each token’s `in_slots`.
- `char_ids` `[B, L, S]`: zeros, filled with each token’s `chars`.
- `diac_labels` `[B, L, S]`: filled with `-100`, then each token’s `labels`.
- Optional `lm_labels` `[B, L]`: only needed when masking loss on prefix tokens (default when omitted: `input_ids` with padded positions set to `-100`).

For lines of ordinary undiacritized Arabic text (used to avoid forgetting), encode them with `encode(tok, line, plain=True)`. This guarantees the exact same per-letter `in_slots` (`1` per owned character) and `char_ids` that an undiacritized prompt gets at inference time, while keeping every entry of `diac_labels` at `-100`. Never encode plain lines with `plain=False` (which would teach class `0` labels), and never collapse multi-letter tokens to a single `[1]` slot with `char_ids = [0]` (which creates a train/inference mismatch).

## 8. Step D: the diacritic embedding module (FDAEmbedding)

Parameters (kept in `float32`):

- `diac`: `Embedding(19, d)` with `padding_idx=0`. Rows: `0` padding, `1` to `17` the classes, `18` `OTHER`. Row `0` is zero; other rows are `normal(0, 0.02)`.
- `pos`: `Embedding(16, d)`, `normal(0, 0.02)`. Tells which character inside the token a slot belongs to.
- `char`: `Embedding(45, d)` with `padding_idx=0`, `normal(0, 0.02)`, row `0` zero. Tells which character sits in the slot (`0` padding, `1` non-Arabic/unknown, `2..44` the Arabic letter table).
- `mlp`: `Linear(3d, d)`, `GELU`, `Linear(d, d)`. The last `Linear` has weight and bias initialized to zero.

Forward, inputs `diac_ids [B, L, S]` and `char_ids [B, L, S]`:

1. Find the real slots: `(b, t, s) = (diac_ids != 0).nonzero(as_tuple=True)`. Only these slots are processed (if none, return zeros of shape `[B, L, d]`).
2. Under `torch.amp.autocast(device_type=..., enabled=False)` so the module stays strictly `float32` even inside an outer `fp16` autocast context:
   `e = concat(diac(diac_ids[b, t, s]), pos(s), char(char_ids[b, t, s]))`, shape `[N, 3d]`.
3. `h = mlp(e.float())`, shape `[N, d]`.
4. Sum the `h` vectors of each token (`index_add_` into a float32 zero tensor of shape `[B*L, d]`) and reshape to `[B, L, d]`. Padding slots are never processed, so they contribute nothing.

Because the last layer of `mlp` is zero-initialized, the output is identically zero at step 0.

## 9. Step E: the full model (`QwenFDA`)

Components: the pretrained causal LM (`self.lm`), `self.fda` (`FDAEmbedding`), `self.slot` (`Embedding(16, d)`, `normal(0, 0.02)`), a 3-depth scalar layer mix `self.layer_weights` (`Parameter(zeros(3))` over tapped intermediate layers + final hidden state), and a diacritic head: `Linear(d, d)`, `GELU`, `LayerNorm(d)`, `Linear(d, 17)`. The head reuses `self.fda.char`.

Forward pass (`mode='causal'` default, or `mode='bidirectional'`):

1. `emb = self.lm.get_input_embeddings()(input_ids)`, shape `[B, L, d]`.
2. **Input corruption & diacritic dropout (training, causal mode only):**
   - With probability `corrupt_p` per token (`0.1` default, only when `diac_labels is not None`), `corrupt_inputs` replaces **only labeled Arabic letter slots** (`(diac_labels != -100) & (char_ids >= 2) & (1 <= diac_in <= 17)`) with plausible wrong marks sampled from `CORRUPT_TABLE` (consonants swap within vowel/shadda/tanwin neighborhoods; `أ` only among `{none, fatha, damma, sukun}`; `إ` only `{none, kasra}`; `ة` only vowels/tanwin; `ا`, `آ`, `ى`, `ٱ` never corrupted). Plain-text lines (`plain=True`), padding, punctuation, digits, and `OTHER` slots are never modified.
   - Optionally, with probability `drop_p` per sequence (`0.0` default, or `0.1` in mixed training), set all non-zero `diac_in` slots of the selected sequences to `1` while keeping `diac_labels`, matching `plain=True` format identically.
3. **Fusion:** `x = emb + self.fda(diac_in, char_ids).to(emb.dtype)`.
4. **Memory-efficient backbone call (no `output_hidden_states=True`, no full `[B, L, V]` logits):**
   - Call the transformer backbone directly (`backbone.model` for Qwen2/Llama/Mistral, or `backbone.transformer` for GPT/Jais-style models), using lightweight forward hooks on two intermediate layers (`tap_indices`, around 1/3 and 2/3 depth: e.g., layers `7` and `15` of `24` in Qwen2.5-0.5B) plus `bb_out.last_hidden_state`.
   - Standardize each of the 3 tapped tensors with parameter-free `F.layer_norm(f.float(), (d,))` and combine via `softmax(self.layer_weights.float())` to obtain `h_feat` (`[B, L, d]`, float32). This gives the head access to intermediate morphological/syntactic features without keeping all 24 layer activations in VRAM.
5. **Context & LM loss by mode:**
   - **Causal mode (`mode='causal'`):**
     - `ctx = F.pad(h_feat[:, :-1], (0, 0, 1, 0)) + emb.float()`, shape `[B, L, d]`.
     - `lm_labels` defaults to `input_ids.masked_fill(attention_mask == 0, -100)`.
     - Compute `lm_loss` via `_chunked_lm_loss`: flatten shifted `last_hidden[:, :-1]` and `lm_labels[:, 1:]`, keep only valid positions (`shift_y != -100`), and accumulate `F.cross_entropy(lm_head(h_chunk).float(), y_chunk, reduction='sum')` in chunks of `lm_chunk_size` (`512` default) wrapped with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` when training, divided by valid token count. This avoids materializing `[B, L, V]` logits and gradients (~2.5–5 GB on Qwen's 152k vocab at 4k tokens) while matching `CrossEntropyLoss` to `< 1e-6`.
   - **Bidirectional mode (`mode='bidirectional'`):**
     - Force neutral input diacritics (`diac_in = torch.where(diac_in != 0, 1, 0)`) so zero label information enters the input.
     - Expand the 2D `attention_mask` into a 4D non-causal padding mask `[B, 1, L, L]` (requiring `sdpa` or `eager` attention, not `flash_attention_2`).
     - `ctx = h_feat + emb.float()` (reads `h_feat[t]` directly; safe because input diacritics are all neutral).
     - `lm_loss = None` (next-token LM loss is invalid under full attention).
6. **Diacritic loss (shared by both modes):**
   - Select labeled Arabic letter slots only: `b, t, s = ((diac_labels != -100) & (char_ids >= 2)).nonzero(as_tuple=True)`.
   - Compute `logits = self.head_logits(ctx[b, t], s, char_ids[b, t, s])` in `float32` (`autocast` disabled), shape `[N, 17]`.
   - `diac_loss = F.cross_entropy(logits.float(), diac_labels[b, t, s])`.
   - `loss = diac_loss if lm_loss is None else lm_loss + self.diac_weight * diac_loss`.

## 10. Losses

`total = lm_loss + w * diac_loss`, with `w = 1.0` as the default (in `mode='bidirectional'`, `total = diac_loss`). Lower `w` (`0.3`) if the language loss degrades; raise it if the diacritic loss stays flat.

## 11. Training procedure

Stage 1 (new modules only): call `model.freeze_base(True)` so all parameters of `self.lm` are frozen. Train `fda`, `slot`, `head`, and `layer_weights`. `AdamW`, learning rate `1e-3`, weight decay `0.01`, warmup of 3 percent of steps, 1 to 3 epochs over the diacritized data.

Stage 2 (transformer layers + new modules): either attach LoRA adapters on the attention projections (recommended on a 16 GB T4; PEFT keeps base weights frozen automatically), or call `model.freeze_base(False)` to unfreeze the transformer blocks while **explicitly keeping the input token embeddings and `lm_head` frozen** (`requires_grad=False`) per Rule 1. Learning rate `2e-5` for unfrozen transformer blocks (`1e-4` to `2e-4` for LoRA matrices) and `2e-4` for the new modules. Cosine decay.

Precision on a T4: the free Colab T4 lacks native `bf16`, so use `torch.amp.autocast('cuda', dtype=torch.float16)` with `torch.amp.GradScaler('cuda')`. Note that PyTorch `GradScaler` requires all **trainable** parameters to be stored in `float32`:
- In Stage 1 or Stage 2 with LoRA, you can load the frozen base `self.lm` in `float16` (~1 GB) while keeping the trainable new modules (`fda`, `slot`, `head`, `layer_weights`) and LoRA weights in `float32`.
- In full unfrozen Stage 2 (no LoRA), keep `self.lm` in `float32` as well.
- `FDAEmbedding`, `head_logits`, and `h_feat` mixing run with `autocast(enabled=False)` so they always stay in `float32`.
- Test fp16 stability over the first 200–300 steps and watch for NaN/inf or excessive scaler backoffs; if overflow persists with Qwen2, run the base model in `float32` with smaller batches and gradient accumulation.

Data mix: diacritized corpora (Hadith + Tashkeela, excluding Quran) are smaller than general Arabic corpora, so mix ~20–30% diacritized lines (`encode(..., plain=False)`) with ~70–80% ordinary undiacritized Arabic lines (`encode(..., plain=True)`). Optionally set `drop_p=0.1` in causal training to drop all input diacritics (`1` on all real slots) on 10% of diacritized sequences while keeping their labels.

Memory note: `FDAEmbedding` processes only real slots, the diacritic head processes only labeled Arabic letter slots, `_run_backbone` avoids `output_hidden_states=True`, and `_chunked_lm_loss` avoids `[B, L, V]` logits. On a 16 GB T4, enable gradient checkpointing (`model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})`), use sequences of 256–512 tokens, small micro-batches with gradient accumulation, and `lm_chunk_size=256` or `512`.

Base model: Qwen2.5-0.5B is the default example. Because Arabic is a smaller share of Qwen's pretraining mix and its tokenizer may split Arabic words more finely, measure tokens per Arabic word on your corpus before committing. Any causal decoder that accepts `inputs_embeds` can be used (for example, `Jais-family-590m` is described in its model card as having 141B Arabic tokens and an Apache-2.0 license, using ALiBi and `trust_remote_code=True` — verify its `inputs_embeds` support, embedding scaling, layer attribute path `.transformer.h`, and fast tokenizer offset mappings before training).

## 12. Inference

All inference functions in section 16 share `factorize`, `align_slots`, and `encode`:

1. **Causal diacritization of an undiacritized sentence (`diacritize_causal`):** strip any stray marks via `factorize(text)[0]`, align tokens (`align_slots`), and run a single `O(L)` KV-cached left-to-right pass over `t = 0 .. L-1`. At step `t`, `ctx_t = h_prev + emb[t]` (`h_prev = 0` at `t = 0`) predicts slots with `char_id >= 2` via `head_logits(...).argmax(-1)`. The token and its predicted diacritic input slots (`preds + 1`) are passed through `fda` and advanced one step in the KV cache to produce `h_prev` for `t + 1`. Finally `rebuild_text` attaches canonical Unicode marks to the surface.
2. **Autoregressive generation of diacritized text (`generate_diacritized`):** encode the prompt, run it through `_run_backbone(..., use_cache=True)`, then at each step sample `next_id` from `lm_head(last_hidden[:, -1])`, decode incrementally (`clean_up_tokenization_spaces=False`, waiting cleanly across split multi-byte UTF-8 boundaries via `.rstrip('\ufffd')`), predict the newly completed token's diacritic slots from `h_prev + emb_next`, emit the diacritized piece, and advance the KV cache with `emb_next + fda(diac_next, char_next)`.
3. **Addressing right-context case endings without label leakage:**
   - **Prefix format (`encode_prefix_pair` + `diacritize_prefix`):** feed `[undiacritized prefix (plain=True)] + [sep_id] + [diacritized target]` to the causal model, with `diac_labels = -100` and `lm_labels = -100` on the prefix and separator. At inference, prime the KV cache once on the undiacritized prefix + separator, then run `_decode_token_sequence` over the target tokens. Every target token has full right context with zero label leakage and no mask modification.
   - **Bidirectional mode (`mode='bidirectional'` + `diacritize_bidirectional`):** pass a 4D non-causal padding mask `[B, 1, L, L]` (under `sdpa` or `eager` attention, not `flash_attention_2`), force all input diacritics to neutral (`1` per real slot), and read `ctx = h_feat + emb` directly at `t`. Diacritization runs in a single parallel forward pass (`diacritize_bidirectional`). Note that a pretrained causal decoder must be fine-tuned in Stage 2 (e.g., via mixed causal + bidirectional training or a bidirectional LoRA adapter) for full attention to work reliably.

## 13. Validation checklist (all must pass before training)

1. **Alignment:** for 10,000 random corpus lines, every non-whitespace surface character is owned by at most one token (all of them if `<= 16` non-space chars per token), and no whitespace character is owned.
2. **Round trip:** rebuilding text from `surface` and `cls` returned by `factorize` equals `unicodedata.normalize('NFC', text).replace(TATWEEL, '')` on lines without `OTHER` (up to mark order, e.g., shadda before vowel). Report lines containing `OTHER` separately.
3. **Mark coverage:** over the corpus, `0` Arabic combining marks remain in `surface`, and the share of `OTHER` slots among Arabic letters (`char_id >= 2`) is well below `1%`.
4. **Zero start (in `fp32`):** with the model in `eval()` mode, `corrupt_p=0.0`, and `torch.float32` (never `fp16` autocast, where rounding can exceed `1e-5`), verify that `QwenFDA` `lm_loss` matches `self.lm(input_ids=..., attention_mask=..., labels=...).loss` within `1e-5`.
5. **Gradients & freeze checks:**
   - Stage 1 (`freeze_base(True)`): after backward, every parameter in `self.lm` has `grad is None`, while `fda.mlp[2].weight`, `layer_weights`, `slot.weight`, and `head` have non-zero gradients.
   - Stage 2 (`freeze_base(False)`): verify `get_input_embeddings().weight.requires_grad` and `get_output_embeddings().weight.requires_grad` remain `False` and have `grad is None` after backward, while transformer blocks receive gradients.
6. **No leakage:** in `eval()` mode (`corrupt_p=0.0`), modify `diac_in[:, t]` and assert:
   - In `mode='causal'`: `out['ctx'][:, t]` does not change (`allclose` within `1e-6`).
   - In `mode='bidirectional'`: `out['ctx']` across the entire sequence does not change (`allclose` within `1e-6`).
7. **Plain-text, label & corruption hygiene:** verify `encode(tok, line, plain=True)` sets every label to `-100` while matching `in_slots` length and `char_ids` of `plain=False`; verify punctuation/digits (`char_id < 2`) receive `-100` in `encode(..., plain=False)`; verify `corrupt_inputs(..., p=1.0)` leaves `plain=True` rows, `char_ids < 2`, and `ا`/`آ`/`ى`/`ٱ` completely unchanged.
8. **KV-cache & chunked-loss equivalence:** verify in `fp32` that `_chunked_lm_loss` matches unchunked `CrossEntropyLoss` within `1e-5`, and `diacritize_causal` with non-zero `fda` matches full-sequence `forward(..., mode='causal')` predictions.
9. **Shapes:** assert `[B, L, S]` and `[B, L, d]` shapes inside `forward`.

## 14. Evaluation plan

1. **Metrics (`compute_der_wer`):**
   - Evaluate **only** Arabic letter slots (`char_id >= 2` and `gold_cls != OTHER`), grouped into contiguous Arabic words so punctuation and digits never dilute DER/WER.
   - Report both **DER** (share of Arabic letters whose predicted class differs from gold) and **WER** (share of Arabic words with at least one wrong letter):
     - **With case endings:** all evaluated Arabic letters in each word.
     - **Without case endings:** exclude the case-ending letter of each word — `w[-1]` normally, and **`w[-2]`** when `len(w) >= 2`, `surface[w[-1]] in ('ا', 'ى')`, `gold_cls[w[-1]] == 0`, and `gold_cls[w[-2]] in (6, 12)` (`tanwin fath` or `shadda + tanwin fath`, as in `كِتَابًا` and `هُدًى`). Words with zero remaining stem letters are excluded from without-case WER.
   - Report separately for **Hadith** and **Tashkeela** (the primary in-domain test sets). If an out-of-domain Quran test set is evaluated zero-shot, use a Standard Imlaei test set (Classical Uthmani Quran is out of scope until Uthmani mark classes are added).
2. **Baselines (same data & compute budget):**
   - (a) Plain LoRA fine-tuning on raw diacritized text with the original tokenizer and no factorization (prefix-to-target format).
   - (b) Same base model + diacritic head without FDA input embeddings (surface-only control).
   - (c) Full FDA model (`QwenFDA` — causal, prefix, and optionally bidirectional Stage 2), alongside your from-scratch encoder as reference.
3. **Perplexity drift:** measure next-token perplexity of the unmodified base model vs the fine-tuned FDA model on held-out undiacritized MSA/Arabic text to confirm no language-modeling forgetting.

Test hygiene: hold out all test splits before training, deduplicate overlaps between Hadith and Tashkeela, and use multiple seeds if budget permits.

## 15. Common errors to avoid

- Adding diacritics to the tokenizer vocabulary, resizing embeddings, or unfreezing `embed_tokens` / `lm_head` in Stage 2 (violates Rule 1).
- Tokenizing diacritized text instead of `surface`.
- Applying orthographic normalization (alef unification `أ/إ/آ -> ا`, `ة -> ه`, `ى -> ي`) or `NFKC` before `factorize`. (Unicode `NFC` inside `factorize` is safe and prevents decomposed `ا + U+0653/U+0654` loss.)
- Leaving Arabic marks in `surface`, or mapping unknown mark combinations to class `0` instead of `OTHER` (`-100`).
- Training or evaluating diacritic labels on punctuation/digits (`char_id < 2`), or using class `0` as a label for plain lines.
- Collapsing plain-text tokens to `[1]` with `char_ids=[0]` instead of `encode(..., plain=True)`, or running `corrupt_inputs` on plain-text lines and `ا`/`آ`/`ى`/`ٱ`.
- Giving the diacritic head no letter identity (`char_ids`), or adding a `LayerNorm` / random projection right after `emb + fda(...)`.
- Predicting token `t`'s diacritics from `h[t]` instead of `h[t-1]` in causal mode, or passing non-neutral `diac_in` in bidirectional mode.
- Letting whitespace own a slot.
- Passing both `input_ids` and `inputs_embeds` to `self.lm`, using a slow tokenizer without `offset_mapping`, or running `output_hidden_states=True` / full `[B, L, V]` fp32 logits on a T4.
- Using `bf16` on a T4, storing trainable parameters in `fp16` with `GradScaler`, or running the `1e-5` zero-start check under `fp16` autocast instead of `fp32`.

## 16. Reference implementation

```python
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
N_CLS = len(COMBOS)      # 17 predicted classes, ids 0..16
OTHER = N_CLS            # input-only class 17 (input slot 18), label -100
MAX_SLOTS = 16
CHARS = [chr(c) for c in range(0x0621, 0x064B)] + [chr(0x0671)]
CHAR2ID = {c: i + 2 for i, c in enumerate(CHARS)}   # 0 = pad, 1 = non-Arabic/unknown
N_CHARS = len(CHARS) + 2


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
    token_chars = []
    for t, (a, b) in enumerate(offs):
        own = [c for c in range(a, b) if owner[c] == -1 and not surface[c].isspace()]
        for c in own:
            owner[c] = t
        token_chars.append(own[:max_slots])
    return ids, token_chars


def encode(tok, text, max_slots=MAX_SLOTS, plain=False):
    surface, cls = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    in_slots, labels, chars = [], [], []
    for own in token_chars:
        if own:
            ch_ids = [CHAR2ID.get(surface[c], 1) for c in own]
            in_slots.append([1] * len(own) if plain else [cls[c] + 1 for c in own])
            labels.append([
                -100 if (plain or cls[c] == OTHER or ch_id < 2) else cls[c]
                for c, ch_id in zip(own, ch_ids)
            ])
            chars.append(ch_ids)
        else:
            in_slots.append([1])
            labels.append([])
            chars.append([0])
    return ids, in_slots, labels, chars


def encode_prefix_pair(tok, text, sep_id, max_slots=MAX_SLOTS):
    p_ids, p_in, p_lab, p_ch = encode(tok, text, max_slots=max_slots, plain=True)
    t_ids, t_in, t_lab, t_ch = encode(tok, text, max_slots=max_slots, plain=False)
    ids = p_ids + [sep_id] + t_ids
    in_slots = p_in + [[1]] + t_in
    labels = p_lab + [[]] + t_lab
    chars = p_ch + [[0]] + t_ch
    lm_mask = [0] * (len(p_ids) + 1) + [1] * len(t_ids)
    return ids, in_slots, labels, chars, lm_mask


def collate(batch, pad_id, max_slots=MAX_SLOTS):
    L, B = max(len(b[0]) for b in batch), len(batch)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn = torch.zeros(B, L, dtype=torch.long)
    diac_in = torch.zeros(B, L, max_slots, dtype=torch.long)
    char_ids = torch.zeros(B, L, max_slots, dtype=torch.long)
    diac_lab = torch.full((B, L, max_slots), -100, dtype=torch.long)
    has_lm_mask = len(batch[0]) == 5
    lm_labels = torch.full((B, L), -100, dtype=torch.long) if has_lm_mask else None
    for i, item in enumerate(batch):
        ids, sl, lb, ch = item[:4]
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        attn[i, :n] = 1
        if has_lm_mask:
            m = torch.tensor(item[4], dtype=torch.bool)
            lm_labels[i, :n] = torch.where(m, input_ids[i, :n], -100)
        for t in range(n):
            k = len(sl[t])
            diac_in[i, t, :k] = torch.tensor(sl[t])
            char_ids[i, t, :k] = torch.tensor(ch[t])
            if lb[t]:
                diac_lab[i, t, :len(lb[t])] = torch.tensor(lb[t])
    out = dict(input_ids=input_ids, attention_mask=attn, diac_in=diac_in,
               char_ids=char_ids, diac_labels=diac_lab)
    if has_lm_mask:
        out['lm_labels'] = lm_labels
    return out


def _build_corrupt_table():
    # Shape [N_CHARS, N_CLS + 2, 4]: 4 plausible wrong input ids per (char_id, diac_in)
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
    table = torch.arange(N_CLS + 2).view(1, -1, 1).repeat(N_CHARS, 1, 4)
    no_corrupt = {chr(0x0627), chr(0x0622), chr(0x0649), chr(0x0671)}  # ا آ ى ٱ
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


def corrupt_inputs(diac_in, char_ids, diac_labels, p=0.1):
    if diac_labels is None or p <= 0:
        return diac_in
    eligible = (diac_labels != -100) & (char_ids >= 2) & (diac_in >= 1) & (diac_in <= N_CLS)
    tok_has_label = eligible.any(dim=-1, keepdim=True)
    tok_mask = (torch.rand(diac_in.shape[:2], device=diac_in.device).unsqueeze(-1) < p) & tok_has_label
    table = CORRUPT_TABLE.to(diac_in.device)
    choice = torch.randint(0, 4, diac_in.shape, device=diac_in.device)
    plausible = table[char_ids, diac_in, choice]
    return torch.where(eligible & tok_mask, plausible, diac_in)


class FDAEmbedding(nn.Module):
    def __init__(self, d, n_in=N_CLS + 2, n_chars=N_CHARS, slots=MAX_SLOTS):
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
    def __init__(self, name='Qwen/Qwen2.5-0.5B', diac_weight=1.0,
                 dtype=torch.float32, lm_chunk_size=512, lm=None):
        super().__init__()
        if lm is None:
            from transformers import AutoModelForCausalLM
            self.lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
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
        self.diac_weight = diac_weight
        self.lm_chunk_size = lm_chunk_size

    def _lm_parts(self):
        base = self.lm.get_base_model() if hasattr(self.lm, 'get_base_model') else self.lm
        backbone = getattr(base, 'model', None) or getattr(base, 'transformer')
        layers = getattr(backbone, 'layers', None) or getattr(backbone, 'h')
        lm_head = self.lm.get_output_embeddings() or getattr(base, 'lm_head')
        return backbone, layers, lm_head

    def freeze_base(self, freeze=True):
        for p in self.lm.parameters():
            p.requires_grad = not freeze
        # Rule 1: token embeddings and lm_head stay frozen in every stage
        emb = self.lm.get_input_embeddings()
        if emb is not None:
            for p in emb.parameters():
                p.requires_grad = False
        head = self.lm.get_output_embeddings()
        if head is not None:
            for p in head.parameters():
                p.requires_grad = False

    def head_logits(self, ctx, slot_idx, char_idx):
        with torch.amp.autocast(device_type=ctx.device.type, enabled=False):
            return self.head(ctx.float() + self.slot(slot_idx).float() + self.fda.char(char_idx).float())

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
        shift_h = last_hidden[:, :-1, :].reshape(-1, last_hidden.size(-1))
        shift_y = lm_labels[:, 1:].reshape(-1)
        keep = shift_y != -100
        shift_h, shift_y = shift_h[keep], shift_y[keep]
        n_valid = shift_y.numel()
        if n_valid == 0:
            return last_hidden.sum() * 0.0
        total = last_hidden.new_zeros((), dtype=torch.float32)
        need_ckpt = torch.is_grad_enabled() and (
            shift_h.requires_grad or any(p.requires_grad for p in lm_head.parameters())
        )
        def _chunk_ce(h_part, y_part):
            return F.cross_entropy(lm_head(h_part).float(), y_part, reduction='sum')
        for i in range(0, n_valid, self.lm_chunk_size):
            hc, yc = shift_h[i:i + self.lm_chunk_size], shift_y[i:i + self.lm_chunk_size]
            if need_ckpt:
                total = total + checkpoint(_chunk_ce, hc, yc, use_reentrant=False)
            else:
                total = total + _chunk_ce(hc, yc)
        return total / n_valid

    def forward(self, input_ids, attention_mask, diac_in, char_ids,
                diac_labels=None, lm_labels=None, corrupt_p=0.0, drop_p=0.0,
                mode='causal'):
        B, L = input_ids.shape
        assert diac_in.shape == (B, L, MAX_SLOTS) and char_ids.shape == (B, L, MAX_SLOTS)
        emb = self.lm.get_input_embeddings()(input_ids)
        if mode == 'bidirectional':
            diac_in = torch.where(diac_in != 0, 1, 0)
            x = emb + self.fda(diac_in, char_ids).to(emb.dtype)
            min_val = torch.finfo(emb.dtype).min
            attn_bool = attention_mask.bool()
            mask_4d = torch.where(attn_bool[:, None, None, :], 0.0, min_val).to(emb.dtype)
            mask_4d = mask_4d.expand(B, 1, L, L)
            _, h_feat, _ = self._run_backbone(x, attention_mask=mask_4d, use_cache=False)
            ctx = h_feat + emb.float()
            lm_loss = None
        elif mode == 'causal':
            if self.training:
                if corrupt_p > 0 and diac_labels is not None:
                    diac_in = corrupt_inputs(diac_in, char_ids, diac_labels, corrupt_p)
                if drop_p > 0:
                    keep_seq = (torch.rand(B, 1, 1, device=diac_in.device) >= drop_p)
                    diac_in = torch.where((diac_in != 0) & (~keep_seq), 1, diac_in)
            x = emb + self.fda(diac_in, char_ids).to(emb.dtype)
            last_hidden, h_feat, _ = self._run_backbone(x, attention_mask=attention_mask, use_cache=False)
            ctx = F.pad(h_feat[:, :-1], (0, 0, 1, 0)) + emb.float()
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
                loss = ctx.sum() * 0.0
        return dict(loss=loss, lm_loss=lm_loss, diac_loss=diac_loss,
                    diac_logits=logits, ctx=ctx)


@torch.no_grad()
def _predict_token_slots(model, ctx_t, char_row, n_real, max_slots=MAX_SLOTS):
    ar_slots = [s for s, ch in enumerate(char_row) if ch >= 2]
    diac_t = torch.zeros(1, 1, max_slots, dtype=torch.long, device=ctx_t.device)
    diac_t[0, 0, :n_real] = 1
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
            model, h_prev + emb[:, t].float(), char_row, n_real, max_slots)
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
    return _decode_token_sequence(model, surface, ids, token_chars, h_prev, None, max_slots)


@torch.no_grad()
def diacritize_prefix(model, tok, text, sep_id, max_slots=MAX_SLOTS):
    model.eval()
    device = next(model.parameters()).device
    surface, _ = factorize(text)
    ids, token_chars = align_slots(tok, surface, max_slots=max_slots)
    if not ids:
        return surface
    p_ids, p_in, _, p_ch = encode(tok, surface, max_slots=max_slots, plain=True)
    pref_batch = collate([(p_ids + [sep_id], p_in + [[1]], [[] for _ in range(len(p_ids) + 1)], p_ch + [[0]])],
                         tok.pad_token_id or 0, max_slots=max_slots)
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
    batch = collate([(p_ids, p_in, p_lab, p_ch)], tok.pad_token_id or 0, max_slots=max_slots)
    batch = {k: v.to(device) for k, v in batch.items()}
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
def generate_diacritized(model, tok, prompt, max_new_tokens=32, max_slots=MAX_SLOTS):
    model.eval()
    device = next(model.parameters()).device
    _, _, lm_head = model._lm_parts()
    p_ids, p_in, p_lab, p_ch = encode(tok, prompt, max_slots=max_slots, plain=False)
    if not p_ids:
        bos = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 0)
        p_ids, p_in, p_lab, p_ch = [bos], [[1]], [[]], [[0]]
    batch = collate([(p_ids, p_in, p_lab, p_ch)], tok.pad_token_id or 0, max_slots=max_slots)
    emb = model.lm.get_input_embeddings()(batch['input_ids'].to(device))
    x = emb + model.fda(batch['diac_in'].to(device), batch['char_ids'].to(device)).to(emb.dtype)
    last_hidden, h_feat, past = model._run_backbone(x, use_cache=True)
    h_prev = h_feat[:, -1]

    gen_ids, prev_clean, pieces = [], '', [prompt]
    eos_id = tok.eos_token_id
    for _ in range(max_new_tokens):
        next_id = int(lm_head(last_hidden[:, -1, :]).argmax(dim=-1).item())
        if eos_id is not None and next_id == eos_id:
            break
        gen_ids.append(next_id)
        curr_clean = tok.decode(
            gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).rstrip('\ufffd')
        new_piece = curr_clean[len(prev_clean):]
        prev_clean = curr_clean
        non_ws = [c for c in new_piece if not c.isspace()][:max_slots]
        char_row = [CHAR2ID.get(c, 1) for c in non_ws] if non_ws else [0]
        n_real = len(char_row)
        next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
        emb_next = model.lm.get_input_embeddings()(next_t)
        diac_t, preds_map = _predict_token_slots(
            model, h_prev + emb_next[:, 0].float(), char_row, n_real, max_slots)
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
```

Usage:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
diac_data = [encode(tok, line, plain=False) for line in open('diacritized.txt', encoding='utf-8')]
plain_data = [encode(tok, line, plain=True) for line in open('plain_arabic.txt', encoding='utf-8')]

model = QwenFDA().cuda()
model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

# Stage 1: train only fda, slot, head, layer_weights
model.freeze_base(True)
batch = collate(diac_data[:4] + plain_data[:4], tok.pad_token_id or 0)
batch = {k: v.cuda() for k, v in batch.items()}
out = model(**batch, corrupt_p=0.1, drop_p=0.1)
out['loss'].backward()

# Stage 2: unfreeze transformer layers while keeping embeddings & lm_head frozen (or attach LoRA)
model.freeze_base(False)
assert not model.lm.get_input_embeddings().weight.requires_grad

# Inference & evaluation
pred = diacritize_causal(model, tok, 'كتب الولد كتابا، ١٢.')
metrics = compute_der_wer([('كَتَبَ الْوَلَدُ كِتَابًا، ١٢.', pred)])
```

## 17. Optional variant: concat-projection fusion

If you prefer the paper’s concat-projection form, use `x = W · [emb ; diac_vec]` with `W` of shape `[d, 2d]` initialized as `[I | 0]` (identity on the first half, zeros on the second), no `LayerNorm` after it, and keep the rest of the pipeline unchanged. At step 0 it is identical to the residual version, so the fp32 zero-start check in section 13 must still pass.

## 18. Appendix: design questions and answers

These are the questions asked while this specification was written, with the answers kept here so that the reasoning stays with the spec.

### 18.1 Residual add or concat-projection?

Use the residual add. At initialization both are an exact no-op, but the residual version is simpler, has fewer ways to go wrong, and its non-linear MLP gives the diacritics more room to interact with the token. The concat-projection form with `W = [I | 0]` is only worth it if you want to keep the paper’s name and structure (section 17).

### 18.2 Is a dataset needed?

Yes. The diacritic table, the letter table, the position table, the MLP, layer mix, and the head start untrained, so this is fine-tuning, and it needs diacritized text such as Hadith and Tashkeela (Quran training is currently excluded).

- Size to aim for on a T4: roughly 5 to 20 million words of diacritized text (about 10 to 40 million tokens). Even 2 to 5 million words is enough to prove that the pipeline works.
- Cleaning: filter out partially diacritized lines in Tashkeela, or ignore their labels. Noisy labels hurt more than a smaller dataset does.
- Test sets: hold out the test data before training and remove any overlap between Tashkeela and Hadith.
- Mix: keep 70 to 80 percent ordinary undiacritized Arabic in the training mix, encoded with `encode(..., plain=True)` so labels are `-100` while input format matches inference.

### 18.3 How does the model get case endings right?

The model does not learn grammar rules explicitly. It learns statistical patterns of which ending follows which context, from the diacritized data. A correct case ending depends on the role of the word in the sentence, which often depends on the words after it. The causal design sees only the left context, which caps accuracy on these endings. Section 12 gives two leak-free ways to give the model the right context: the prefix format (`encode_prefix_pair` / `diacritize_prefix`) and bidirectional attention with neutral input diacritics (`mode='bidirectional'` / `diacritize_bidirectional`). Report accuracy with and without case endings (section 14, handling `tanwin fath` before final bare `ا`/`ى`), so that you can see how well the model handles them.

### 18.4 What can the model do?

- Undiacritized input, diacritized output: yes, this is the main task. Section 12 describes and section 16 implements `diacritize_causal`, `diacritize_prefix`, and `diacritize_bidirectional`.
- Correcting wrong diacritics: not automatically, because the given diacritics are fed in as input and bias the predictions. The reliable method is to strip the diacritics (`factorize` then `plain=True`), re-predict them, and flag the differences. `corrupt_inputs` (`corrupt_p=0.1`) also trains the model to resist its own exposure-bias mistakes during autoregressive decoding.
- Partially diacritized text: possible, by keeping the given diacritics and predicting only the missing ones.

### 18.5 Can it be trained on a free Colab T4?

It is feasible with Qwen2.5-0.5B, with limits.

- Memory: the T4 has no efficient `bf16`, so use `fp16` autocast with a `GradScaler` (keeping trainable parameters and the new modules in `float32`). Avoid `output_hidden_states=True` and avoid full `[B, L, V]` logits via `_chunked_lm_loss` + gradient checkpointing (`use_reentrant=False`). Sequences of 256–512 tokens with LoRA in Stage 2 fit comfortably on a 16 GB T4.
- Time: rough throughput is on the order of a few thousand tokens per second depending on sequence length and chunk size; measure it on the first 100 steps. Free sessions disconnect, so save checkpoints to Google Drive often.
- Quality: expert-level Arabic grammar cannot be promised from a 0.5B model, and published diacritization systems still make errors on case endings. First prove the pipeline on 1 to 2 million words, then scale up.
- If the only goal is best diacritization accuracy on a free T4, a bidirectional encoder is easier to get right than a causal decoder. The decoder pays off when you also need fluent generation.

### 18.6 Why LoRA, and what stays frozen?

The token embedding table and `lm_head` stay frozen in **every** stage (Rule 1). The diacritic table, letter table, position table, MLP, layer mix, slot table, and diacritic head are trained. LoRA adds small low-rank matrices (rank 8 to 16) next to the attention projections inside the transformer layers (~1% of parameters) without touching embeddings.

Recommended order: run Stage 1 first (`freeze_base(True)`) and measure DER/WER. Then run Stage 2 (LoRA preferred on a T4, or `freeze_base(False)` which keeps embeddings & `lm_head` frozen) and compare both on the same held-out set.

### 18.7 What are the lookup tables for?

| Table | Rows | Answers |
|---|---|---|
| Token embedding (the model’s own, frozen) | about 152,000 | Which token is this? |
| Diacritic embedding | 19 (padding, 17 classes, OTHER) | Which diacritic is this? |
| Position embedding | 16 | Which letter inside the token carries it? |
| Letter embedding (shared with head) | 45 | Which character sits in the slot? |

The position table encodes slot offset inside a token (sentence token positions are handled by RoPE/ALiBi). For each non-padding slot `(b, t, s)`, `FDAEmbedding` computes `mlp([diac, pos, char])` and sums across slots of token `t`. At step 0 the final linear layer of `mlp` is zero, so `fda` outputs exact zeros and starts preserving the pretrained LM distribution identically.

### 18.8 Review log (v1 -> v2 -> v3)

#### v1 -> v2

| # | Point | Verdict | What was done in v2 |
|---|---|---|---|
| 1 | Head had no letter identity | Real | Added `char` embedding to both `FDAEmbedding` and `head_logits` |
| 2 | Bidirectional option leaked labels | Real | Rewrote section 12 with neutral inputs and `h[t]` |
| 3 | Unknown mark combinations became class 0 | Real | Added `OTHER` class (`-100` label) and full combining-mark stripping |
| 4 | Framing vs original FDA tokenizer | Framing | Clarified as factorization + residual diacritic fusion on pretrained LM |
| 5 | Qwen2.5-0.5B weak Arabic base | Partly verified | Added base-model checks and Jais-590M candidate note |
| 6 | Padding waste | Real | Sparse indexing of real/labeled slots only |
| 7 | No evaluation plan | Real | Added section 14 (DER, WER, baselines, perplexity drift) |
| 8a | Whitespace owning slot 0 | Real | Whitespace skipped in `align_slots` / `encode` |
| 8b | Teacher forcing / exposure bias | Real | Added `corrupt_inputs` (`corrupt_p`) |
| 8c | `bf16` on T4 | Real | Changed to `fp16` + `GradScaler` |

#### v2 -> v3

| # | Point | Verdict | What was done in v3 |
|---|---|---|---|
| 1 | `corrupt_inputs` corrupted plain lines, unlabeled slots, and bare alefs uniformly | Real, critical | Restricted to labeled Arabic letter slots (`diac_labels != -100` & `char_ids >= 2`) using `CORRUPT_TABLE` with Arabic letter constraints |
| 2 | Plain-text format ambiguous & mismatched inference | Real, critical | Added `encode(..., plain=True)` (per-letter neutral slots `1`, real `char_ids`, `-100` labels) and fixed `drop_p` |
| 3 | Decomposed hamza/maddah & wrong normalization rationale; Quran Uthmani holes | NFC fixed; Quran Uthmani deferred | Added `unicodedata.normalize('NFC', text)` in `factorize` and fixed the normalization explanation; Uthmani Quran (`U+06E1`, `vowel + U+0670`) intentionally not implemented because Quran training is out of scope |
| 4 | DER inflated by punctuation/digits (`class 0`) and `tanwin fath` case-ending rule | Real | `encode` sets `-100` for `char_id < 2`; `compute_der_wer` filters `char_id >= 2` and skips `w[-2]` for `tanwin fath` before trailing bare `ا`/`ى` |
| 5 | Stage 2 `freeze_base(False)` unfroze tied embeddings & `lm_head` | Real | `freeze_base(False)` now keeps both `get_input_embeddings()` and `get_output_embeddings()` frozen |
| 6 | Full `[B, L, V]` fp32 logits + `output_hidden_states=True` OOM on T4 | Real | Replaced `self.lm(...)` with `_run_backbone` + checkpointed `_chunked_lm_loss` |
| 7 | Final-layer-only features weak for morphology | Real | Added forward hooks on ~1/3 and ~2/3 depth layers mixed with `last_hidden_state` via `F.layer_norm` + learned softmax weights |
| 8 | Zero-start check in `fp16`, missing inference/prefix/bidirectional code | Real | Specified `fp32` for check 4 and added tested implementations for causal/prefix/bidirectional/generation inference |
