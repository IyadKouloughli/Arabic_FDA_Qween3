# Phase 5A.1.2 — Narrator Provenance Repair Report

## 1. Executive summary

Phase 5A.1.2 adds extraction-only private source attestations and subject-bound narrator biography/evaluation checks.

The implementation now requires private attestation objects created by deterministic extraction, document hashes, exact offsets, exact passages, source URLs, identity binding, and subject binding. It also reprocesses LLM narrator candidates through deterministic extraction.

No live Gemini/Tavily calls or live 110-query evaluation were run.

## 2. Original defects repaired

1. Caller/LLM constructed records could pass eligibility with plausible Boolean and provenance fields.
2. Lineage, death, and reliability facts could be assigned to the requested narrator.
3. A recognized scholar/book and grade could become an evaluation without proving the judgment subject.

## 3. Files changed

- `app/schemas/evidence.py`
  - Added private `NarratorSourceAttestation` and `NarratorEvaluationAttestation` dataclasses.
  - Added Pydantic private attributes `_narrator_attestation` and `_evaluation_attestation`.
- `app/agents/evidence_extractor.py`
  - `_extract_narrator_from_text` creates source and evaluation attestations.
  - Added exact source offsets/hash metadata and subject-bound extraction checks.
  - LLM narrator candidates are reprocessed deterministically.
- `app/services/evidence_quality.py`
  - `narrator_is_usable` requires private source attestation and verifies exact source offsets/passage.
  - `narrator_evaluation_is_usable` requires private evaluation attestation and matching subject.
- `tests/test_phase5a12_narrator_provenance_security.py`
  - Added 18 production-path security tests.

No grading, Matn, search, provider, retry, routing, Gemini, or Tavily configuration was changed.

## 4. Source-derived provenance

Each deterministic narrator record stores:

- SHA-256 document hash.
- Private document content.
- Source URL.
- Character start/end offsets.
- Exact source passage.
- Entry identity and identity basis.
- Identity/biography subject rule.
- Private evaluation attestations.

Eligibility verifies the hash, URL, identity, offsets, exact source substring, and exact evidence excerpt.
Plain Pydantic fields and dictionaries cannot populate the private attestations through normal schema construction.

## 5. Biography subject binding

The extractor rejects cross-person facts such as:

- `نسبه عبد الله بن لهيعة`.
- `مات أبو قلابة بالشام`.
- `وكان عبد الله بن لهيعة ثقة`.

It accepts only explicit target-linked or verified entry-local `هو`/`ولد`/`روى` subject evidence.
Ambiguous facts leave `biography_verified=False`.

## 6. Scholarly evaluation subject binding

The extractor rejects cross-person, ambiguous, and general judgments. It accepts an explicit relationship such as `قال الذهبي في أبي هريرة: ثقة`.

Every accepted evaluation stores exact passage offsets, document hash, source URL, requested narrator, actual subject, scholar/book, and subject rule.

## 7. Stable-ID and LLM handling

Stable IDs establish identity only; they do not validate unrelated facts in a multi-person passage.

For the general LLM fallback, model-suggested narrator names are reprocessed through `_extract_narrator_from_text`; model verification flags, provenance, URLs, excerpts, and evaluations are discarded unless deterministic source evidence produces new attestations.

## 8. Tests

- Phase 5A.1.2 security suite: **18 passed, 0 failed**.
- Existing Phase 5A.1 suite: **16 passed, 0 failed**.
- Existing Phase 5A suite: **11 passed, 0 failed**.
- Existing Phase 3 suite: **17 passed, 0 failed**.
- Full offline suite: **107 passed, 0 failed**.
- Skipped: **0**.

The full suite was run with mock provider settings. No live Gemini/Tavily calls or live 110-query evaluation were run.

## 9. Remaining limitations

- Subject binding is conservative and heuristic.
- Unstructured or ambiguous layouts may abstain.
- A malicious provider can supply internally consistent but incorrect structured metadata.
- Private Python attributes are not cryptographically secure against arbitrary code in the same process.
- Live provider behavior remains to be validated independently.

## 10. Verdict

**IMPLEMENTED — READY FOR INDEPENDENT AUDIT**