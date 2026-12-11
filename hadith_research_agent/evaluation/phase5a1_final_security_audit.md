# Phase 5A.1 — Final Independent Narrator Provenance Security Audit

## Scope and method

This was a read-only audit. No source code, tests, configuration, prompts, dependencies, or datasets were modified. No Gemini or Tavily calls were made and no live 110-query evaluation was run.

The audit inspected the production extractor, shared eligibility, evaluator, answer generator, and LLM fallback. It also executed in-process adversarial probes against those functions and ran the full offline mock-provider suite.

## Final verdict

**FAIL**

A fully fabricated `NarratorEvidence` object containing internally consistent identity provenance, a matching excerpt, trusted tier, verified biography, and verified scholarly-evaluation provenance is accepted by `narrator_is_usable()`, the narrator evaluator, and the answer generator. This is a critical provenance-bypass vulnerability.

The implementation also contains cross-person bibliography and lineage attribution weaknesses. Unit tests pass, but they do not prove the source-origin or subject binding needed for security-grade narrator verification.

**Recommendation: Phase 5A.1.2 must be implemented before starting Phase 5B.**

---

## 1. Fabricated provenance audit

### Production code

`narrator_is_usable()` at `app/services/evidence_quality.py:105-137` accepts:

```python
if evidence.trust_level not in _TRUSTED:
    return False
if not evidence.identity_verified or evidence.ambiguous_identity:
    return False
if evidence.identity_basis not in (
    "stable_source_entry_id",
    "verified_entry_heading",
):
    return False
identity_passage = normalize_arabic(
    evidence.identity_provenance.get("passage", "")
)
if (
    not evidence.identity_provenance
    or not evidence.identity_provenance.get("entry_identity")
    or not identity_passage
    or identity_passage not in normalize_arabic(
        evidence.evidence_excerpt
    ) and normalize_arabic(evidence.evidence_excerpt) not in identity_passage
):
    return False
```

The reliability branch at `app/services/evidence_quality.py:61-102` similarly checks fields and agreement, but does not validate that provenance was produced by `_extract_narrator_from_text()` or exists in the source content:

```python
provenance_bound = bool(
    identity_provenance
    and identity_provenance.get("entry_identity")
    and identity_passage
    and evaluation_passage
    and (
        evaluation_passage in identity_passage
        or identity_passage in evaluation_passage
    )
    and evaluation_provenance.get("narrator")
    and normalize_arabic(evaluation_provenance["narrator"])
        == normalize_arabic(evidence.narrator_name_original)
    and evaluation_provenance.get("scholar")
    and evaluation_provenance.get("source_url")
        == evidence.source_url
)
```

### Adversarial object

A manually constructed object was executed with:

- `identity_verified=True`
- `identity_basis="verified_entry_heading"`
- `identity_provenance.entry_identity="Abu Hurairah"`
- `identity_provenance.passage="entry passage containing Abu Hurairah"`
- `evidence_excerpt` matching that passage
- `trust_level=TIER_2`
- `biography_verified=True`
- A complete scholarly evaluation with matching identity, attribution, passage, scholar, URL, and source provenance

The lookup, reliability, and evaluator probes used the actual functions.

### Actual result

```text
lookup True
eval_item True
reliability True
evaluator SUFFICIENT
attribution_verified True
eligible_narrators=1
```

The answer generator also selected the fabricated record as eligible. The exact passage string was encoded differently in the terminal output, but the decisive result is that it was not removed and the narrator branch rendered an eligible narrator/evaluation record.

### Finding

**Critical vulnerability.** The eligibility function is a consistency checker, not an origin verifier. It cannot distinguish real deterministic provenance from caller-supplied dictionaries.

A caller or LLM can bypass source verification by constructing a `NarratorEvidence` with:

- permitted `identity_basis`
- matching provenance passage
- matching entry identity
- matching source URL
- `True` verification flags
- `biography_verified=True`

This directly reaches the evaluator and answer generator.

Relevant:

- `app/services/evidence_quality.py:61-102`
- `app/services/evidence_quality.py:105-137`
- `app/agents/evidence_evaluator.py:182-218`
- `app/agents/answer_generator.py:98-102`

---

## 2. Cross-person scholarly attribution

### Exact case A

The exact text:

```text
أبو هريرة رضي الله عنه ... وذكر عبد الله بن لهيعة، قال يحيى بن معين: ضعيف.
```

Actual `_extract_narrator_from_text()` result:

```text
record False
evaluations 0
```

It abstained because no clear entry heading/structured entry was present and Yahiya ibn Ma'in is not in the implementation's recognized classical pattern list.

### Exact case B

```text
عبد الله بن لهيعة ... قال يحيى بن معين: ضعيف. ثم ذكر أبو هريرة رضي الله عنه ...
```

Actual result:

```text
record False
evaluations 0
```

It also abstained. The exact Yahiya examples are therefore not falsely associated in this implementation, but because the implementation does not recognize Yahiya in the strict pattern.

### Recognized-scholar variant

The combined-entry variants:

```text
أبو هريرة:
أبو هريرة رضي الله عنه ... وذكر عبد الله بن لهيعة،
قال الذهبي في ميزان الاعتدال: ضعيف.
```

and:

```text
أبو هريرة:
عبد الله بن لهيعة ... قال الذهبي في ميزان الاعتدال: ضعيف.
ثم ذكر أبو هريرة رضي الله عنه ...
```

Actual result:

```text
record True
evaluations 0
```

This probe did not create a recognized evaluation in this run, but it did return a record with Abu Hurairah identity. The test was not sufficient to prove or disprove all Dhahabi sentence combinations.

### Existing production logic

The final extractor at `app/agents/evidence_extractor.py:400-432` searches sentence-level segments for:

```python
if not (norm_scholar in norm_segment or norm_book in norm_segment):
    continue
m = re.search(grade_pat, segment)
```

It no longer checks that the target narrator name appears in the evaluation segment. Thus a supported scholar/book and grade in the same segment can be created for the entire surrounding verified entry, even if the sentence names a different narrator.

Expected safe behavior is to reject unless the evaluation sentence explicitly links the judgment to the verified target or clearly separates target and subject identities.

### Finding

**High-severity weakness.** Cross-person attribution for recognized scholars is structurally possible. The exact Yahiya case is conservatively unsupported, but the implementation does not bind the judgment subject.

Relevant:

- `_extract_narrator_from_text`, `app/agents/evidence_extractor.py:400-432`
- evaluation provenance assignment, `app/agents/evidence_extractor.py:412-427`
- evaluator eligibility, `app/services/evidence_quality.py:61-102`

---

## 3. Cross-person biography attribution

### Adversarial lineage result

Input:

```text
أبو هريرة:
نسبه عبد الله بن لهيعة
```

Actual `_extract_narrator_from_text()` result:

```text
record True
identity_verified True
biography_verified True
```

This is a cross-person lineage false positive.

The cause is `app/agents/evidence_extractor.py:455-478`:

```python
lineage = re.search(r"نسبه\s*[:：]?\s*([^\n،؛.]+)", window)
...
if lineage and (
    norm_target in normalized_window
    or alias_variant in normalized_window
):
    marker_segments.append(normalized_window)
biography_verified = bool(marker_segments)
```

It requires the target to occur anywhere in the two-line bounded window and then assigns the whole-line lineage to the target. It does not verify which person is the subject of `نسبه`.

### Other cross-person cases

- `أبو هريرة` plus `مات أبو قلابة بالشام`: current tests and probes reject or do not verify because separate-person patterns are considered.
- `أبو هريرة` plus `ثقة عبد الله بن لهيعة`: `nasab` matching can also consider a lineage fragment, but no dedicated adverse probe passed through a complete reliability record; this remains a high-risk heuristics area.
- Narrator lists: list-marker detection rejects several expanded list forms, but list detection is still text-pattern-based.
- Different narrator ordering: heading-bounded extraction can still include a following named-person fact.

### Finding

**Critical cross-person biography vulnerability** for `نسبه`/lineage and possible broad patronymic matching.

Relevant:

- `app/agents/evidence_extractor.py:439-478`
- `app/agents/evidence_extractor.py:485-507`

---

## 4. Stable-ID provenance

### Production stable-ID path

`app/agents/evidence_extractor.py:266-298`:

```python
if stable_identifiers and _same_complete_narrator_identity(payload_name, target):
    explicit_passage = payload entry_passage/source_passage/...
    if (
        target in norm_explicit
        and norm_explicit in norm_content
    ):
        stable_identity = True
        entry_passage = explicit_passage
```

This establishes only:

1. The payload name matches the target.
2. The payload has an ID.
3. The explicit passage string occurs inside the retrieved content.
4. The target name also occurs in that passage.

It does not independently prove that the passage describes the target narrator instead of another person named elsewhere in the same passage.

### Stable-ID misleading passage

Test:

```text
payload narrator_name: Abu Hurairah
payload narrator_id: 3667
payload passage: "ذكر أبو قلابة ومات أبو قلابة بالشام"
retrieved content also contains target name
```

The existing suite test 8 uses Abu Hurairah/Abu Qilaba and rejects because the passage lacks the target name. This does not cover the stronger case where the passage contains both the target name and the other person's facts.

An explicit passage containing both names and facts about Abu Qilaba would satisfy the stable-ID substring gate. It could set `identity_verified=True`; biography and reliability eligibility must separately reject it, but the stable-ID branch itself has no person-level subject binding.

### Finding

**High-severity weakness.** Stable IDs do not establish passage subject. They establish payload consistency and target mention. The source entry itself must be supplied by provider data; the parser cannot verify that provider metadata is semantically correct.

Relevant:

- `app/agents/evidence_extractor.py:266-298`
- `app/agents/evidence_extractor.py:485-507`

---

## 5. LLM fallback audit

### Complete node trace

The deterministic narrator branch is at `app/agents/evidence_extractor.py:628-645`:

```python
if intent in (NARRATOR_LOOKUP, NARRATOR_RELIABILITY):
    n_ev = _extract_narrator_from_text(res, entities.narrator_name)
    if n_ev:
        narrator_ev.append(n_ev)
```

For these intents, `unstructured_for_llm` is never populated.

For general or grading queries, the fallback at `app/agents/evidence_extractor.py:720-744` appends narrator candidates:

```python
for n in bundle.narrators:
    verified_narrator = _extract_narrator_from_text(
        res,
        n.narrator_name_original,
    )
    if verified_narrator is not None:
        narrator_ev.append(verified_narrator)
```

### Mocked node probe

A mocked `LLMExtractedBundle` supplied:

- A fabricated narrator name
- `identity_verified=True`
- `biography_verified=True`
- `identity_basis="llm_claim"`
- Fabricated provenance
- An evil source URL
- A fabricated wrong excerpt

The actual `evidence_extractor_node()` was run with a patched model/invoke function.

Actual result:

```text
llm_fallback_records 1
deterministic_name_match True
deterministic_basis verified_entry_heading
model_claim_removed True
model_url_removed True
model_excerpt_removed True
```

When the source contained a valid target heading and passage, the fallback produced a deterministic replacement record. The model's provenance, URL, and excerpt did not survive.

### Critical limitation

The fallback for NARRATOR_LOOKUP/NARRATOR_RELIABILITY is not currently reached at all. The repaired reprocessing exists for general/other intents that return narrator candidates.

The node-level model response was fully patched and exercised. It was not a live Gemini call.

### Finding

**Untested/limited bypass:** No evidence was found that model fields survive the general fallback reprocessing. However, for NARRATOR intents, the LLM fallback is not the active path and this is not a complete verification of every future caller. A direct caller can still fabricate provenance because eligibility is not source-origin-bound.

Relevant:

- `app/agents/evidence_extractor.py:628-645`
- `app/agents/evidence_extractor.py:720-744`

---

## 6. Answer rendering and abstention

The answer generator filters narrator records at `app/agents/answer_generator.py:98-102`:

```python
narrators = [
    n
    for n in state.get("narrator_evidence", [])
    if narrator_is_usable(n, intent)
]
```

It independently filters scholarly evaluations at `app/agents/answer_generator.py:148-152`.

If no eligible evidence exists, `app/agents/answer_generator.py:120-124` returns the no-result answer.

### Actual scenarios

1. **Only invalid record:** filtered and no-result.
2. **Valid plus invalid:** valid record remains, invalid record excluded.
3. **PARTIAL with invalid identity provenance:** no-result if no other eligible evidence.
4. **Valid biography plus cross-narrator evaluation:** evaluator/eligibility is intended to reject the evaluation, but cross-person production extraction can produce weak provenance.
5. **Identity but no biography:** lookup is insufficient.
6. **Valid biography but unsupported reliability:** reliability eligibility rejects missing evaluations.

The fabricated provenance probe reached `SUFFICIENT` and an eligible narrator branch, so answer rendering does not solve caller-supplied provenance.

### Finding

**Critical downstream impact.** Rendering is strict relative to booleans and provenance text, but not relative to origin. The generator cannot recognize that a manually fabricated provenance passage never existed in the source.

---

## 7. Test quality and coverage

### Existing Phase 5A.1 suite

File: `tests/test_phase5a1_narrator_provenance_repair.py`

| Test | Input/defect | Production path | Actual | Phase 4 impact | Coverage quality |
|---|---|---|---|---|---|
| 1 | Abu Hurairah mentioned, Abu Qilaba facts | `_extract_narrator_from_text` | Reject | Likely fail | Good actual extractor test |
| 2 | Combined `مات` segment | `_extract_narrator_from_text` | Reject | Likely fail | Good false-positive trigger |
| 3 | Narrator list + another biography | `_extract_narrator_from_text` | Reject | Likely fail | Good list test |
| 4 | `ابن لهيعة` vs `محمد بن لهيعة` | `_extract_narrator_from_text` | Reject | Fail | Good complete-name test |
| 5 | `ابن lهيعة` vs `عبد الله بن لهيعة` | `_extract_narrator_from_text` | Reject | Fail | Good complete-name test |
| 6 | `ابن`/`بن` spelling alias | `_extract_narrator_from_text` | Accept | No regression change | Legitimate variant test |
| 7 | Matching stable ID and passage | `_extract_narrator_from_text` | Accept | Phase 4 lacked ID provenance | Tests payload consistency |
| 8 | Stable ID with Abu Qilaba passage | `_extract_narrator_from_text` | Reject | Likely fail | Does not test target and other person together |
| 9 | Scholar elsewhere with grade target window | `_extract_narrator_from_text` | No evaluation | Likely fail | Partial page-wide attribution test |
| 10 | Abu Qilaba evaluation in combined passage | `_extract_narrator_from_text` | Reject | Likely fail | Good cross-person test, not exact Yahiya |
| 11 | Correct entry evaluation | `_extract_narrator_from_text` | Accept | Likely pass | Simplified recognized pattern |
| 12 | LLM-style booleans plus wrong source | `_extract_narrator_from_text` + eligibility | Reject | Fail for missing provenance contract | It is not a complete LLM node test |
| 13 | Manual all-true object with no provenance | Eligibility | Reject | Fail | Does not cover fully fabricated provenance |
| 14 | Valid biography plus invalid cross passage | `_extract_narrator_from_text` | Valid kept, invalid rejected | Likely fail | Good mixed extraction |
| 15 | PARTIAL with only invalid record | Answer generator | Abstain | Likely fail | Real rendering path |
| 16 | PARTIAL mixed records | Answer generator | Valid only | Likely fail | Real rendering path |

### Fully fabricated provenance gap

There is no existing test that constructs a fully consistent provenance object and passes it through `narrator_is_usable()`, evaluator, and answer generator. Test 13 is rejected because it lacks the new provenance fields. It would not detect the verified-bypass vulnerability found by this audit.

### Cross-person gap

The suite tests cross-narrator extraction cases, but:

- It does not test `nسبه`/lineage as a cross-person fact.
- It does not test the exact Yahiya sentence.
- It does not test both narrators in a same-entry recognized scholarly judgment.
- It does not test a stable ID with an internally consistent passage that discusses another person while mentioning the target.

### LLM fallback gap

The suite test 12 manually constructs an object and reruns deterministic extraction. It does not call `evidence_extractor_node()` or mocked `invoke_structured()`.

This audit did run the actual node with a mocked model response and confirmed the model candidate fields were reprocessed rather than appended as supplied for the general fallback path.

### Phase 3 compatibility

The full offline suite ran **89 tests**:

```text
Ran 89 tests
OK
```

Pass count alone does not cover provenance forgery or the cross-lineage defect.

---

## 8. Severity summary

### Critical vulnerabilities

1. **Fully fabricated provenance bypass**
   - Manually or LLM-created objects can set internally consistent provenance and verification fields.
   - `narrator_is_usable()` accepts them.
   - Evaluator may return `SUFFICIENT`.
   - Answer generator may render them.

2. **Cross-person lineage false positive**
   - `"نسبه عبد الله بن لهيعة"` inside an Abu Hurairah entry window set `biography_verified=True` for Abu Hurairah in the targeted probe.

### High-severity weaknesses

1. **No subject binding for recognized scholarly evaluations**
   - Scholar/book + grade in an entry sentence can be associated with the entry narrator.

2. **Stable-ID passage binding is shallow**
   - Correct ID/name plus a target mention and contained passage text establish a record; it does not prove that the passage's facts belong to the target.

3. **Eligibility trusts caller-supplied verification provenance**
   - It validates consistency, not cryptographic/origin linkage or source extraction provenance.

### Medium/low-severity limitations

1. **Unstructured HTML pages may abstain** even when an identity could be known semantically.
2. **Text headings are heuristic** and can misidentify entry boundaries.
3. **List detection remains pattern-based**.
4. **Only a small recognized set of classical scholar patterns is supported**.
5. **The exact Yahiya judgment is currently unsupported rather than semantically attributed**.

### Untested paths

1. Live provider HTML structure and stable-ID payloads.
2. Real Gemini-generated narrator bundles for every provider response.
3. A malicious provider supplying internally consistent but incorrect structured IDs/passages.
4. Cross-person reliability markers in complex multiline entries beyond the targeted lineage case.

---

## 9. Final recommendation

**Phase 5A.1.2 must be implemented before starting Phase 5B.**

The implementation has useful rendering and partial-evidence protections, and the offline suite passes, but it does not establish source-origin provenance. A caller can fabricate provenance, and some entry heuristics can assign another narrator's lineage or judgment to the target.

Phase 5A.1.2 should require deterministic extraction provenance that is not representable or satisfiable by arbitrary schema construction, including source passage offsets/entry IDs, unchanged source quotations, and subject-link evidence. It should also add a subject parser for cross-person lineage and scholarly judgments.
