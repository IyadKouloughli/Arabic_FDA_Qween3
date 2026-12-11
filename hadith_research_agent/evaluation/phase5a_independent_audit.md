# Phase 5A — Independent Implementation Audit

## Scope

This is a read-only audit of the completed Phase 5A implementation. No live Gemini or Tavily requests were made and no code or test changes were made by this audit.

## 1. Identity verification

### Assignment of `identity_verified`

`NarratorEvidence.identity_verified` is a schema field defaulting to `false` in `app/schemas/evidence.py`:

```python
identity_verified: bool = False
ambiguous_identity: bool = False
```

In `_extract_narrator_from_text`, `identity_verified=True` is assigned only after one of two gates passes:

1. `stable_identity=True`, requiring both a stable source ID and an exact normalized payload name match.
2. `contextual_identity=True`, requiring a same-segment exact name match plus a context marker.

Relevant code:

```python
stable_identity = bool(
    stable_identifiers
    and normalize_arabic(payload_name) == norm_target
)
contextual_identity = bool(linked_segments)

if not (stable_identity or contextual_identity):
    return None

identity_verified=True
identity_basis="stable_source_entry_id" if stable_identity else "exact_name_contextual_entry"
```

The final assignment is in `app/agents/evidence_extractor.py`, `_extract_narrator_from_text`.

### Exact evidence required

The production extractor first requires the complete normalized target name or a supported `ابن`/`بن` variant to occur in the page. It then selects split segments containing that name. A segment is accepted only if it contains one of:

```python
"ولد", "توفي", "مات", "روى عن", "روى له", "حدث", "الراوي",
"ثقة", "صدوق", "ضعيف", "كذاب", "متروك", "مجهول", "لا بأس به",
"الجرح", "التعديل", "النسب", "كنيته", "الكنية",
```

and does not contain one of:

```python
"قائمة", "قائمه", "سرد الرو", "ذكروا"
```

It also must return a stable ID and exact payload name, or such a contextual segment.

### Page-wide name appearance

A name appearing elsewhere on the page does not by itself set `identity_verified=True`. It must occur in a selected segment that also passes the markers and list exclusion checks. However, the segment check is not entry-boundary-aware, so a segment containing the requested name and biography/death material about another narrator can still pass.

### Ibn/Ben matching

The rule in `_extract_narrator_from_text` does:

```python
name_variants = [norm_target]
if norm_target.startswith("ابن "):
    name_variants.append("بن " + norm_target[len("ابن "):])
name_match = any(variant in norm_content for variant in name_variants)
```

For a target beginning with `ابن`, it accepts the corresponding `بن` spelling in the page. For example, `ابن لهيعة` and `بن لهيعة` are equivalent for matching. This is a substring rule, not a full-person disambiguator.

### Overlapping-name confusion

Yes. A target such as `ابن لهيعة` can match the surname segment in multiple possible people. The text does not verify that the surname belongs to the full requested person. Likewise, names containing shared full-name segments can be confused unless the stable-ID path is available.

`contextual_identity` is therefore stronger than page-wide matching but still weaker than explicit source-entry identity.

### Stable IDs

Stable IDs are not inferred from names or URLs. `_extract_narrator_from_text` reads explicit payload keys:

```python
"narrator_id", "narrator_entry_id", "entry_id", "person_id"
```

The ID path requires `normalize_arabic(payload_name) == norm_target`. Thus a stable ID can verify identity only when the source payload supplies both an ID and matching name.

There is no URL/narrator-ID derivation and no fabricated ID generation in this function.

The `narrator_identifiers` result is also copied only from those payload keys.

### High confidence without verification

An unverified record can have high `identity_confidence` if manually constructed or if produced by another extraction path. The default is `0.0`; `_extract_narrator_from_text` assigns `0.90` or `0.95` together with `identity_verified=True`.

For independently constructed schema objects, `identity_confidence=0.95` does not establish identity. `narrator_is_usable` explicitly requires `identity_verified=true` and rejects `ambiguous_identity=true`.

## 2. Biography verification

### Assignment

`biography_verified` is assigned in `_extract_narrator_from_text`:

```python
normalized_window = normalize_arabic(window)
lineage = re.search(r"نسبه\s*[:：]?\s*([^\n،؛.]+)", window)
nasab = re.search(r"(?:ابن|بن)\s+[^\n،؛.]{3,80}", window)
biography_verified = bool(
    any(marker in normalized_window for marker in biography_markers)
    or lineage
    or nasab
)
```

The markers are:

```python
"ولد", "توفي", "مات", "روى عن", "روى له", "الراوي",
"النسب", "كنيته", "الكنية", "لأبيه", "أمه",
```

It also adds any match of `نسبه ...` or any broad `ابن/بن ...` regex.

### Entry/ passage binding

The passage is `window`, the first local segment that passed target-name/context checks. It is not required to come from a verified source-entry heading or stable entry boundary. In the stable-ID branch, the payload ID/name establishes identity, but the helper does not separately verify that `window` belongs to the stable entry; it merely copies the entry ID and uses the selected window.

### Abu Hurairah/Abu Qilaba

The first Abu Hurairah/Abu Qilaba test returns `None`, so it cannot pass currently. But this is because the synthetic segment does not contain enough accepted context markers; the implementation remains capable of false association if a segment has the requested name plus a marker and discusses a different narrator.

Example:

```text
ذكر أبو هريرة خبرا، ومات أبو قلابة بالشام.
```

would contain the requested full name and `مات`; if split as one segment, `linked_segments` would accept it and `biography_verified=True`.

### Page-wide marker leakage

Biography verification uses `window`, not the whole page, so a marker elsewhere is not directly used unless it appears in the same selected window. However, `window` can itself be a cross-narrator combined segment. No entry-level provenance prevents a marker from the different narrator from validating the record.

## 3. Scholarly evaluation verification

### Field assignment

Within `_extract_narrator_from_text`, a scholarly evaluation is created if:

- `book` or `scholar` appears anywhere in the full content;
- the same window contains a matching grade regex.

At that point, all of these are set unconditionally:

```python
identity_verified=True
attribution_verified=True
source_passage_verified=True
identity_confidence=0.95 if stable_identity else 0.90
```

The evaluation itself has no separate relation check against a named narrator.

### Identity/evaluation connection

The requested narrator identity is carried from the record, but the evaluation's `original_quotation` is `window.strip()`. The code does not verify that the window explicitly names the requested narrator, nor that the evaluation immediately and grammatically belongs to that narrator.

### Evaluation about another narrator

Yes, a production false positive remains possible. If the window contains a grade for another narrator and also satisfies target-name/context logic, the grade regex can create an evaluation, while `identity_verified`, `attribution_verified`, and `source_passage_verified` are set true.

The Phase 5A test 7 does not test this production path. It manually sets `ev.scholarly_evaluations[0].identity_verified=False`.

### Scholar name appearing elsewhere

Yes. The loop uses:

```python
if book in content or scholar in content:
```

Thus a scholar or book appearing anywhere on the page is enough to enter the evaluation branch. Attribution is then marked true if a grade regex matches `window`, even if the scholar name occurs outside that window and does not attribute the matched grade.

## 4. Eligibility and answer rendering

### Shared eligibility

Every narrator record used in rendering is filtered by `narrator_is_usable(n, intent)` in `answer_generator_node`:

```python
narrators = [
    n
    for n in state.get("narrator_evidence", [])
    if narrator_is_usable(n, intent)
]
```

Individual scholarly evaluations are additionally filtered by `narrator_evaluation_is_usable(n, ev)` before rendering.

### Potential bypass

No direct narrator rendering loop bypasses the record filter. The only unfiltered narration section is absent for ineligible records.

The LLM narrator extraction path does append `bundle.narrators` without normalizing or grounding them in `_extract_narrator_from_text`:

```python
narrator_ev.extend(bundle.narrators)
```

Such records may pass rendering only if LLM/model output supplies all required fields and flags, which is unlikely by default but means this path is not transformed through the same extractor identity verification. Shared eligibility remains the final guard.

### PARTIAL or INSUFFICIENT rendering

`answer_generator_node`:

- Exits immediately for `INSUFFICIENT` or `INVALID`.
- Exits for `PARTIAL` only if no eligible hadith, grading, or narrator records remain.
- For `PARTIAL` with eligible narrator records, renders only them.

Therefore unverified narrator evidence is not rendered in the normal node. The partial warning remains, but its warning text does not include excerpts.

### Zero eligible records

If status is `INSUFFICIENT` or `INVALID`, the configured no-result text is returned.

If status is `PARTIAL` or `SUFFICIENT` but the eligible Hadith, grading, and narrator lists are all empty, the same no-result text is returned:

```python
if status in (INSUFFICIENT, INVALID) or (
    not hadiths and not gradings and not narrators
):
    return NO_RESULT_AR / NO_RESULT_EN
```

## 5. Regression test quality

| Test | Scenario and expected result | Production or constructed | Would it fail Phase 4? |
|---|---|---|---|
| Test 1 | Synthetic passage mentions `هريرة` and `أبو ثعلبة`, then discusses Abu Qilaba. Expects no extracted record. | Actual `_extract_narrator_from_text`. | Likely **no**: the old helper searches for a partial token and returns `None` if no old reliability marker appears in the window. The synthetic content does not contain `ثقة`, `صدوق`, `ضعيف`, `كذاب`, or `روى عن`, so it does not expose the old false-positive branch. |
| Test 2 | Passage contains only `هريرة`. Expects no verification. | Actual `_extract_narrator_from_text`. | Likely **no** for the same reason: old partial-token fallback locates `هريرة`, but the window has no old reliability marker and returns `None`. |
| Test 3 | A narrator list contains Abu Hurairah, followed by Abu Qilaba/other biography. Expects no record. | Actual `_extract_narrator_from_text`. | Likely **no**: the old helper may locate `هريرة` but the synthetic window does not contain an old accepted reliability marker. |
| Test 4 | Tier 1, name, and excerpt with no identity verification. Expects unusable. | Manually constructed `NarratorEvidence`, then actual `narrator_is_usable`. | **Yes**: old `narrator_is_usable` accepts trusted tier plus a non-empty name and would make this record usable. |
| Test 5 | Verified identity with no `biography_verified`. Expects lookup `INSUFFICIENT`. | Manually constructed record, actual evaluator. | **Yes**: old lookup logic falls through to `SUFFICIENT` for trusted narrator evidence. |
| Test 6 | Verified biography, no evaluations. Expects reliability `INSUFFICIENT`. | Manually constructed record, actual evaluator. | **Yes**: old reliability branch returns `PARTIAL`, not `INSUFFICIENT`, for missing evaluations. |
| Test 7 | Evaluation marked as another narrator. Expects no reliability eligibility. | Manually constructed record; mutates the new `identity_verified` field. It tests actual eligibility/evaluator logic but not extraction of cross-narrator evaluation. | **Yes** relative to the new strict contract, but **not directly reproducible against Phase 4** because Phase 4 had no evaluation identity-verification field. |
| Test 8 | Verified identity, evaluation, attribution, and passage. Expects sufficiency. | Manually constructed record and actual evaluator. | Likely **no**: old implementation already considered a trusted record with a scholarly-evaluation list sufficient. |
| Test 9 | Partial state plus unrelated Abu Qilaba excerpt under an unverified record. Expects abstention and no excerpt. | Manually constructed state, actual answer generator. | **Yes**: old answer generator passed trusted name-only evidence and rendered its excerpt when intent was narrator lookup/reliability. |
| Test 10 | One valid biography and one unrelated invalid passage. Expects only valid record. | Manually constructed state, actual answer generator and eligibility function. | **Yes**: old generator would pass both trusted name records to rendering and expose the unrelated excerpt. |
| Test 11 | All records ineligible. Expects abstention. | Manually constructed state, actual answer generator. | **Maybe/no**: old generator also exits on `INSUFFICIENT`, so this particular status-only test may pass under Phase 4. It does not test an `INSUFFICIENT`/rendering bypass in the extractor. |

### Existing Test 12

`test_phase3_regression.py::test_12_narrator_judgment_associated_with_correct_narrator` calls the actual `_extract_narrator_from_text`.

It uses one unrelated `ثقة ثبت` judgment and a later exact requested name with `صدوق`; it verifies that the `صدوق` evaluation survives and the unrelated `ثقة ثبت` evaluation does not.

This test would likely pass Phase 4 and only tests the old local-window logic. It does not exercise list-based misassociation or stable-ID behavior.

## Confirmed strengths

- The `NarratorEvidence` and evaluation schemas now explicitly distinguish identity, attribution, and passage provenance.
- `narrator_is_usable` requires trusted source, verified identity, no ambiguity, excerpt/supporting provenance, and intent-specific content.
- `narrator_evaluation_is_usable` requires identity, attribution, source-passage flags, scholar, book, evaluation text, and record identity.
- The evaluator no longer marks any trusted narrator name sufficient just because a record exists.
- The answer generator filters every narrator record through shared eligibility before rendering.
- The normal answer generator does not render `INSUFFICIENT` evidence.
- Stable IDs are read only from explicit source payload keys and are paired with an exact normalized payload name.

## Remaining defects

1. **Identity is segment-based, not entry-boundary-based.** A combined segment naming Abu Hurairah and discussing Abu Qilaba can set both identity and biography verification.
2. **Context markers are too broad.** `مات`, `ولد`, `الراوي`, and lineage regexes can be satisfied by content about another narrator in the same segment.
3. **Ibn/Ben matching is only a two-token substring rule.** It cannot distinguish overlapping full identities.
4. **Scholar attribution is page-wide.** `_extract_narrator_from_text` accepts `book in content or scholar in content`, then marks attribution/passage/identity true for a grade match in `window`.
5. **No explicit evaluation-to-narrator relationship.** The evaluation's quoted window may discuss another narrator.
6. **`narrator_is_usable` trusts caller-supplied flags.** Manually or LLM-created records can set `identity_verified=true`, `biography_verified=true`, and evaluation flags without independent re-verification.
7. **LLM fallback appends narrator bundles without extraction normalization or provenance repair.** `narrator_ev.extend(bundle.narrators)` bypasses `_extract_narrator_from_text` and relies on the bundle schema/default values plus shared eligibility.
8. **List detection is incomplete.** Exclusion is restricted to `قائمة`, `قائمه`, `سرد الرو`, and `ذكروا`; forms such as `أسماء الرواة` or `الروات المذكورون` are not covered.

## Potential false-positive identity cases

- `"أبو هريرة ذكر خبراً، ومات أبو قلابة بالشام"` can make Abu Hurairah a verified identity and Abu Qilaba's death a biography due to `مات`.
- A segment containing `أبو هريرة، أبو قلابة... روى عن فلان` can be associated with Abu Hurairah if the exact name and `روى عن` occur in the combined segment.
- An `ابن لهيعة` query can match `محمد بن لهيعة` or `عبد الله بن لهيعة` and contextual biography if the page is not explicitly entry-bound.
- If a page mentions Ibn Hajar and the target narrator in separate locations, and `window` contains `ثقة`, the evaluator creates an attributable Ibn Hajar judgment for the target narrator.

## Test coverage gaps

- The Abu Hurairah test does not include a biography/reliability marker strong enough to fail the old `_extract_narrator_from_text`.
- Tests 1-3 do not include an explicit stable-ID or a source-entry heading assertion.
- Test 7 mutates a schema flag rather than feeding a real cross-narrator page through `_extract_narrator_from_text`.
- There is no test for a page where the target name and another narrator's marker appear in the same segment.
- There is no test for `أسماء الرواة` or another narrator-list wording.
- There is no test for a page-wide scholar name with grade text in a target-named window.
- No test verifies production output of stable-ID metadata or that a wrong payload name cannot acquire identity.
- No test verifies the LLM narrator bundle fallback.
- Test 11 passes due `INSUFFICIENT` status rather than proving that ineligible records cannot bypass rendering.

## Final verdict

**FAIL**

The implementation is stronger in explicit eligibility and answer filtering, but the core identity and attribution extraction remains capable of assigning a target narrator identity or scholarly evaluation to cross-narrator passage content. The key Abu Hurairah/Abu Qilaba-style false association can still occur in a combined contextual segment, and the scholarly branch marks identity, attribution, and passage verification true based on page-wide scholar/book presence plus a window grade. The regression tests do not exercise these strongest residual false-positive paths sufficiently.
