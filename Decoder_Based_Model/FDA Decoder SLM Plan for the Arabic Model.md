# FDA Decoder SLM: Plan for the Arabic Model

*Prepared November 29, 2026 · Target: finish by Dec 15 for the Dec 19 conference · Hardware: free Colab T4 (Pro maybe later)*

## What the spec tells me about the decoder design

1. **About half of your tokens are `[SPACE]`.** 2.06M of the 4.22M training tokens are ID 6. For a decoder this is expensive: half of your compute and context goes to spaces. Remove the explicit `[SPACE]` token and store a **word-start flag** on each token instead. This is a 1-bit embedding added to the input, plus a tiny head that predicts whether the next token starts a new word. Sequences get about 2× shorter.
2. **Your BPE merges were learned on only 2.1M Hadith words.** General Arabic (news, Wikipedia, QA) will split into many pieces per word. Keep the FDA idea and the ID layout, but **retrain the merges on a mixed corpus**.
3. **Gold `∅` and "unknown" are the same input symbol (ID 7).** Partial diacritics and correction need three states: no mark, a specific mark, and unknown. Use `[MASK_DIAC]` as the "unknown" input. Fix the 5/6 constants drift in the new code.
4. **DeBERTa's L×L×512 relative tensor is why you stopped at 512 tokens.** Use RoPE and PyTorch SDPA instead.

## Size: 300M–700M is not realistic on a free T4

The rule of thumb is 6 × params × tokens of FLOPs. A free T4 realistically gives about 8–10 TFLOPs in fp16. That is about 5k tokens/s at 300M parameters, or about 10k at 150M. With roughly 80–100 GPU-hours across your Colab accounts, you get about **1.5–2B tokens at 300M** and under 1B at 700M. A 700M model also needs about 11 GB for weights and AdamW state alone, which does not leave room on a 16 GB card.

For fluent Arabic, a **smaller model trained on more tokens beats a bigger undertrained one**. My recommendation is **\~200M parameters on \~2B tokens**:

| Setting | Value |
| --- | --- |
| Layers / width | 16 layers, d=1024, 16 heads with 4 KV heads (GQA) |
| Blocks | RMSNorm, SwiGLU (ff 2816), RoPE, QK-norm for fp16 stability |
| Context | 1024 tokens |
| Size | \~215M parameters |
| Precision | fp16 + GradScaler. T4 has no bf16, so keep norms and softmax in fp32 |
| Head | Tied to the shared embedding table, with diacritic rows masked out of the output |

If you buy Pro later, 300M is the ceiling I'd consider. "A bit more than 300M" is only worth chasing if you have access to A100 hours, which are not dependable.

## How to keep your FDA idea

**Embedding.** Keep it nearly unchanged: shared table, slot-position MLP, zero-leakage mask, and concat-projection fusion. Add only the word-start flag.

**One model, two attention modes.** This is the key design choice:

- **Mode G (causal):** generation, QA, hadith tasks. The output is the next surface token, its word-start flag, and optionally its diacritics from a small conditional head.
- **Mode D (bidirectional):** diacritization. A `[DIAC]` mode token switches on full attention, and the diacritic head predicts all character slots in parallel, as in your Phase 3.

A causal model has to choose case endings before seeing the following words. Bidirectional mode fixes that, and it reuses what already gave you 98.6% on Hadith. For fully diacritized generation, the pipeline is:

1. Generate text in mode G.
2. Run mode D over the result.

The conditional diacritic head in mode G is optional. Cut it first if time runs short.

**All three diacritic tasks are one objective.** Take diacritized text and randomly hide 0–100% of the marks (as unknown). Replace some of the rest with wrong marks. Train the model to predict the gold diacritics for every slot. That covers unvocalized input, partial input, and wrong input, so no separate tasks are needed.

## Data

**General Arabic (\~1.2–1.5B tokens, undiacritized).** Take a slice of one pre-filtered web corpus. The ones I found are FineWeb-2 Arabic, ArabicWeb24 (\~28–39B tokens), and the AraMix aggregate (\~178B deduplicated tokens). You only need a small slice, so stream it. Diacritic input is "unknown" and the diacritic loss is ignored for these rows. Do not pseudo-diacritize them with your old model. Its DER on MSA was too high and it would teach noise.

**Diacritized and classical (\~300–500M tokens, repeated 2–3 times):**

- Your Hadith corpus.
- Quran, from Tanzil.
- Tashkeela.
- Sanadset 650K. Its text field is described as the original diacritized hadith, tagged with `<SANAD>` and `<MATN>`. It also has the source book, hadith number and narrator list. Check how much of it is actually diacritized.

**Hadith task data:**

- **Sanad extraction and book:** derived from Sanadset.
- **Grading (sahih/hasan/daif):** the Sunnah.com-based dataset on Hugging Face (freococo) includes grading JSON plus Arabic sanad and matn splits. Its license is CC-BY-NC-SA, fine for a research demo. ADAM-HA only has accepted/rejected labels.
- Build instruction pairs programmatically from these. Do not use an LLM for hadith labels.

**Arabic QA (SFT).** Use context-plus-question datasets so the model learns to answer from provided text, which is exactly what search results will be. Look at Arabic SQuAD-style sets and any Arabic instruction set you can license. I haven't verified any of them, so check availability and licenses.

**Hold-outs.** Exclude your Hadith val/test and the CATT test sets from everything, including Sanadset-derived SFT. Sanadset overlaps with your Hadith corpus.

**Tokenizer v2.**

- Same FDA algorithm and ID layout.
- Reserve about 32 special IDs for `<|user|>`, `<|assistant|>`, `<|search|>`, `<|result|>`, `[DIAC]`, `<SANAD>`, `<MATN>` and so on.
- Add digits and basic Latin characters.
- Train merges on \~60% general text, \~25% classical/Hadith, \~15% Tashkeela.

**Storage tip.** Pre-encode with a word→(pieces, diacritic slots) cache, since word frequency is Zipfian. Store token IDs as `uint16` memmap shards. Store diacritics only for the diacritized subset, packed 4 bits per character.

## Training schedule (Nov 29 → Dec 15)

| Dates | Work |
| --- | --- |
| Nov 29–Dec 1 | Tokenizer v2, encoder, model code, tests |
| Dec 1–2 | \~20M smoke run on Hadith: loss drops, both modes work, resume works |
| Dec 2–10 | **Stage A pretraining**, \~8 days across Colab accounts |
| In parallel, on CPU | MCP server, SFT data, eval scripts, Gradio demo |
| Dec 10–13 | **Stage B SFT**: QA, diacritic tasks, hadith tasks, tool traces |
| Dec 13–15 | Evaluation, demo hardening, buffer |

**Training mix for Stage A:** \~70% mode G and \~30% mode D.

**LR schedule:** use warmup–stable–decay instead of cosine. Colab sessions die unpredictably, and WSD lets you stop or extend any time and run the decay on whatever checkpoint you have. Start the decay after your last long run (Dec 7–8).

**Resumability:** checkpoint to Drive every \~500 steps, including optimizer state and data position.

**Decision gate, Dec 6:** if validation perplexity is still poor, stop pretraining early and move to SFT with the best checkpoint.

## MCP web search

Build a Python MCP server (the official `mcp` SDK's FastMCP) with three tools:

- `web_search(query, k)`, backed by DuckDuckGo or Brave/Tavily.
- `fetch_page(url)`.
- `hadith_lookup(text)`, a local BM25 index over Sanadset and Sunnah.com.

The `hadith_lookup` tool is the one that matters for your hadith goals. A 200M model will not reliably remember which book or grade a hadith has, but retrieval plus the model's judgment can.

Use a simple protocol: the model emits `<|search|>query<|/search|>`, the host calls the tool, and truncated results (\~300 tokens each) go back in a `<|result|>` block. Train a few thousand SFT examples in this format. For the demo, let the host also trigger search on keywords and on hadith inputs, so you do not rely on a small model deciding when to search.

## Honest caveats

- **Open-domain QA will hallucinate** at this size. Retrieval grounding is the realistic path, and it is a good story for the talk.
- **Hadith grading is sensitive.** Present it as "predicts the grading found in the dataset, with the retrieved source shown", never as an authoritative ruling. Put that on a slide.
- **Cut order if time runs short:** (1) conditional diacritic head in mode G, (2) QA breadth, (3) web-search model training, keeping host-triggered search. Keep fluent generation and mode D, since they carry the demo.
- **Optional slide result:** a cheap 20M ablation of FDA embeddings against plain embeddings, measured on LM perplexity and DER.

## Open question

Does your `hadith_data` have book or grading fields? If so, use it as the primary hadith SFT source. Next step: tokenizer v2 and the word-cache encoder script.
