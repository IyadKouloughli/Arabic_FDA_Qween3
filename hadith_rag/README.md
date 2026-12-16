# Local Arabic Hadith RAG

Local Arabic-only retrieval and answer composition over the downloaded
`meeAtif/hadith_datasets` collection. The LLM may provide a short natural-language
response to a retrieved result, but exact Hadith text, grades, chapter lists, and
references are formatted from SQLite source fields. Book/chapter list requests
use deterministic formatting.

The SQLite database keeps **one row per Hadith** with normalized Arabic text,
normalized chapter title, and the source metadata. It does not keep a second,
untouched copy of the Hadith text. The downloaded `data/meeAtif_data/train.json`
remains the raw source used to rebuild SQLite. Qdrant is only the local vector
index and carries identifiers and filter metadata, not a copy of Hadith text.

## Data preparation

`normalize_ar` removes selected invisible characters, all Unicode numeric
characters, non-Arabic-script characters (for example Latin, Cyrillic, Chinese,
and Devanagari), tatweel, and Arabic diacritics/Quranic marks. It spaces
punctuation, flattens line breaks, and collapses whitespace. Arabic letter
variants are not unified. The normalized Hadith text is also the text returned
in answers. English dataset fields are not imported.

The dataset profile in `reports/data_profile.md` describes the observed
33,738-row schema, all six book values, grades (including empty grades), and
seeded example records. The canonical book names and aliases are in
`config/book_aliases.json`.

## Windows setup

From this directory, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

The `data/meeAtif_data/` directory should contain the downloaded `train.json`.
Build the SQLite source database first:

```powershell
python scripts\build_index.py --sqlite-only
```

For dense+sparse BGE-M3 vectors and the chapter collection:

```powershell
python scripts\build_index.py
```

The vector build downloads `BAAI/bge-m3` the first time and can use CUDA when
available. It stores Qdrant data in `data/qdrant/`, checkpoints progress in
`data/index_checkpoint.json`, and verifies SQLite/Qdrant row counts on
completion. Use `--rebuild-sqlite` if you intentionally replace the source
dataset, and `--reset-vectors` to discard and rebuild vector collections.
`--input`, `--database`, and `--qdrant` can point to mounted Drive locations
when indexing in Colab; copy the resulting database and `qdrant/` folder to
Windows unchanged. For a memory-checked, low-batch Colab workflow that saves
verified outputs to Drive, use [build_qdrant_colab.ipynb](./build_qdrant_colab.ipynb).
The notebook accepts either a `hadith_rag` folder uploaded directly to MyDrive
or a `hadith_rag.zip` archive.

## Router configuration and CLI

Copy `.env.example` to `.env` and set `LLM_API_KEY`, optional
`LLM_BASE_URL`, and `LLM_MODEL` for an OpenAI-compatible provider. No provider
or key is hardcoded. Router output is schema-validated and retried once.

```powershell
python -m hadith_rag.cli --query "ما الحديث الذي ورد فيه إنما الأعمال بالنيات؟" --debug
python -m hadith_rag.cli
```

For a single Hadith lookup, the router marks which fields the user requested
(`hadith_text`, `grade`, `book`, or `chapter`), and the response is composed
from only those SQLite fields. The language model generates prose for explicit
explanation requests rather than adding unrequested metadata to direct lookups.
For text lookups, request-only words are removed from the extracted search
phrase, which must be grounded in meaningful words from the user's query.
Ungrounded phrases and routes below `confidence_retrieve` ask for clarification
instead of triggering retrieval.
In an existing conversation, book/grade follow-ups reuse the previous Hadith.
Questions about other collections search for a shared exact matn in SQLite and
exclude the collection already mentioned in the conversation.

The CLI uses BGE-M3, Qdrant, and the BGE reranker when a vector index exists.
`--lexical-only` opts out of model/vector loading and uses SQLite exact/FTS
retrieval; without the reranker, only exact normalized-text matches are treated
as confident answers. Book/chapter lists are direct SQLite lookups.

## Local E5-small retrieval and reranking

The local alternative uses
`mzahran1/arabic-english-e5-small-retrieval` for embeddings and
`mzahran1/arabic-english-reranker-mminilm` for reranking. It runs on CPU and
downloads model weights from Hugging Face on first use. E5 query inputs use the
`query: ` prefix and indexed Hadith/chapter text uses `passage: `.

Hadith retrieval fuses E5 dense results with SQLite word-based BM25, trigram
BM25, and exact-substring results using RRF, then reranks the fused Hadith
records with MiniLM. The evaluator reports these SQLite channels separately;
its `bge_sparse` metric is a different, learned Qdrant vector channel.

The recommended approach is to build the corpus index on Colab using
[build_local_e5_colab.ipynb](./build_local_e5_colab.ipynb). Upload the project
folder or `hadith_rag.zip` to MyDrive, run the notebook, then copy its verified
`qdrant_local_e5_colab/` output folder into this project's `data/` directory.
The notebook writes the SQLite database and index to a new timestamped Drive
folder; it does not overwrite existing BGE or Gemini data.

The local 384-dimensional dense-only indexer is also available if you prefer
CPU indexing on this machine:

```powershell
python scripts\build_local_e5_index.py
```

It processes small batches and checkpoints to
`data/local_e5_full_index_checkpoint.json`; rerunning resumes. The corpus is
never loaded into RAM all at once, though the embedding model remains in memory
while indexing. The model uses a 256-token maximum, so longer records are
truncated for embedding; SQLite still keeps the complete normalized record for
answers.

Use the local index in the CLI and evaluate it separately from BGE:

```powershell
python -m hadith_rag.cli --backend local-e5 --query "ما الحديث الذي ورد فيه إنما الأعمال بالنيات؟" --debug
python scripts\run_eval_v2.py --backend local-e5 --limit 20
python scripts\run_eval_v2.py --backend local-e5
```

The local evaluator writes `reports/eval_results_local_e5.md` by default, so
the BGE report is preserved. It embeds the small, fixed evaluation query set
locally in batches; precomputing those vectors on Colab is unnecessary. Manual
queries are embedded locally at request time. Interactive RAG loads both local
models into memory; close memory-heavy applications first if available RAM is
limited.

## Live router and grounded answer evaluation

The raw-query smoke evaluator sends five selected benchmark questions through
the configured router, local retrieval pipeline, and grounded answer generator:

```powershell
python scripts\evaluate_live_pipeline.py
```

By default, the router uses `gemini-3.5-flash-lite` and grounded answer
generation uses `gemini-3.1-flash-lite` through Google AI Studio's
OpenAI-compatible endpoint. Set `LLM_API_KEY` or `GEMINI_API_KEY` in `.env`;
optional overrides are `LLM_BASE_URL`, `LLM_ROUTER_MODEL`, and
`LLM_GENERATION_MODEL`. The API receives the raw question and retrieved Hadith
records. The script records router field checks, retrieval hits, and answers for
human review; it does not automatically judge answer faithfulness. Generated
answers are followed by source-backed records, while chapter/book list responses
are formatted directly from SQLite without generation.

## Gemini embedding API pilot

The pilot checks that the Google API returns one separate vector per Hadith.
It reads a few normalized records from SQLite and does not modify the database
or either Qdrant index. Set `GEMINI_API_KEY` in the environment or `.env`, then
run:

```powershell
python scripts\test_gemini_embedding.py --limit 4
```

The pilot reads `GEMINI_EMBEDDING_MODEL` from `.env` (default
`gemini-embedding-001`) and uses 768 dimensions. It also accepts `--model` to
override the setting. Google free-tier quotas and data-use terms apply; review
the active limits and terms in AI Studio before sending the full corpus.

To build a separate Gemini index from the existing normalized SQLite database:

```powershell
python scripts\build_gemini_index.py --batch-size 48
```

This writes dense 768-dimensional vectors under `data/qdrant_gemini/` and
checkpoints progress in `data/gemini_index_checkpoint.json`. It refuses to
target the configured BGE Qdrant path. If an API quota interrupts the build,
rerun the same command to resume from the last saved batch.

## Evaluation and checks

```powershell
python scripts\generate_eval_queries.py
python scripts\validate_eval_gold.py
python scripts\run_eval.py
python scripts\calibrate_router.py --limit 100
python -m pytest -q
```

The default evaluation set is the diverse v2 dataset (currently 666 rows),
covering partial quotes, meaning-based and misremembered queries, spelling
noise, book/grade/chapter requests, list requests, dialect, and clarify cases.
The original 200-row dataset is retained as `data/eval_queries_v1.jsonl`.

The raw `query` is passed unchanged to the router. Retrieval normalizes only the
extracted `expected.hadith_text` using `normalize_ar`; chapter filters go through
the same runtime normalization. `validate_eval_gold.py` resolves text anchors
and chapter titles against `arabic_norm` and `chapter_title_norm`, producing
`data/eval_queries_resolved.jsonl`. It currently finds no broken gold. One broad
anchor is reused by 12 query rows and matches 16 records; those queries are
intentionally evaluated against all matching source IDs.

The v2 meaning and misremembered-wording examples are hand-authored and still
need human review before treating semantic scores as a validated benchmark.
Retrieval evaluation requires the built local BGE-M3/Qdrant index and reranker.
Router calibration uses the configured OpenAI-compatible provider; malformed
model output may be retried once. Review the data and choose `--limit` before
running the full set. The previous runner and generator remain available as
`run_eval_v1.py` and `generate_eval_queries_v1.py`.
