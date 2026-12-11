# Phase 5A.1 — Narrator Provenance Repair Report

## Files Changed

- `app/agents/evidence_extractor.py`
  - Replaced segment-wide narrator matching with structured-ID or verified-heading entry extraction.
  - Added complete-identity and supported `ابن`/`بن` alias matching.
  - Bound biography checks to the isolated entry passage.
  - Bound scholarly evaluations to the same entry, exact target name, scholar/book, and grade in that passage.
  - Routed LLM-created narrator records through deterministic `_extract_narrator_from_text`.
- `app/services/evidence_quality.py`
  - Added provenance requirements to narrator lookup and reliability eligibility.
  - Added evaluation provenance checks for passage, source URL, scholar, and target narrator.
- `tests/test_phase5a1_narrator_provenance_repair.py`
  - Added 16 actual-production-path narrator provenance regressions.
- `tests/test_phase5a_narrator_identity_repair.py`
  - Updated manually constructed valid records to include the provenance structure required by the repaired shared eligibility function.
- `tests/test_integration_mocked.py`
  - Changed the short `ابن لهيعة` mock fixture expectation to abstain, because the source only establishes `عبد الله بن لهيعة` and the old result falsely equated overlapping identities.

No changes were made to Hadith grading extraction, grading eligibility, Matn metadata separation, citation logic, search providers, Gemini configuration, Tavily configuration, or the 110-query evaluation.

## Current Extraction and Verification Paths

The local deterministic path was the primary production narrator path:

1. `_extract_narrator_from_text` receives a `RawSearchResult` and requested narrator name.
2. It now first examines explicit structured payload metadata.
3. If no stable entry is established, it searches only explicit heading or `أما <name> في` entry clauses.
4. It extracts only the bounded entry passage and never uses a page-wide name/marker match as identity proof.
5. Biography and reliability evidence are checked from that bounded passage.

The LLM fallback previously appended `bundle.narrators` directly. It now re-verifies each model-suggested name by calling `_extract_narrator_from_text(res, n.narrator_name_original)` and appends only the deterministic result.

## Exact Identity-Verification Procedure

Identity verification is allowed only through:

1. A structured stable-ID entry:
   - A payload value from `narrator_id`, `narrator_entry_id`, `entry_id`, or `person_id` must exist.
   - The payload name must match the complete requested normalized identity.
   - A payload passage must exist in `narrator_entry_passage`, `entry_passage`, `source_passage`, or `biography_passage`.
   - The explicit passage must occur inside the retrieved content and contain the complete target identity or supported alias.
   - Only then is `identity_basis="stable_source_entry_id"`.
2. A clearly identifiable heading or entry clause:
   - A normalized line equal to the complete target, a supported alias, or a heading-prefixed identity may establish the entry.
   - An `أما <complete target> في` clause may establish an entry.
   - The result is `identity_basis="verified_entry_heading"`.
   - Narrator-list markers after or beside the entry reject identity.

The source URL and title alone do not establish identity. Generic page-wide `مات`, `ولد`, `ثقة`, or `روى عن` markers do not establish identity.

## Source-Entry Boundary Procedure

For structured metadata, `entry_passage` is treated as the only passage claimed by the stable entry. It must itself contain the target identity and occur within the retrieved content.

For heading entries, only the heading line and its immediately following line are included. For an explicit `أما <complete target> في` entry clause, only the line beginning at that clause is included. The implementation does not read an arbitrary page window or invent a multi-paragraph boundary. List markers such as `أسماء الرواة`, `الرواة المذكورون`, `رجال الإسناد`, and `ومنهم` reject the extraction.

This remains conservative: unstructured pages without an identifiable entry heading or valid structured entry passage produce no narrator record.

## Stable-ID Passage Linking

The stable-ID path requires:

- A stable ID key.
- A payload name matching the requested complete identity.
- An explicit entry passage.
- The passage being normalized and present in the retrieved content.
- The passage containing the requested complete identity or supported alias.

An ID paired with `مات أبو قلابة بالشام` while identifying Abu Hurairah is rejected because the passage does not contain Abu Hurairah.

## Complete and Aliased Identity Matching

The helper `_same_complete_narrator_identity` compares normalized complete names exactly.

The only special alias is:

- `ابن X` may match `بن X`
- `بن X` may match `ابن X`

This alias is allowed only when both identities have exactly two name tokens. It cannot reduce a full name to a surname or patronymic.

Therefore:

- `ابن لهيعة` does not match `محمد بن لهيعة`.
- `ابن لهيعة` does not match `عبد الله بن لهيعة`.
- A complete two-token `ابن لهيعة` / `بن لهيعة` spelling variant remains supported.

## Biography Linking

`biography_verified` is still separate from identity verification.

The biography passage must come from the verified entry passage. A marker verifies biography only if it occurs in a bounded entry segment and is not a death/birth statement tied to a second identity in the same segment.

Consequently:

- `أبو هريرة ذكر خبراً، ومات أبو قلابة بالشام` does not verify Abu Hurairah biography or death.
- Generic page-wide lineage/death markers do not establish biography.
- Stable entry provenance and heading provenance remain visible in `identity_provenance`.

## Scholarly-Evaluation Linking

Each scholarly evaluation is created only if:

- A recognized scholar name or classical book name and a grade/reliability word occur together in the same sentence-level segment of the bounded entry.
- The passage is associated with the identified entry.

The target narrator need not be repeated in the evaluation sentence if the sentence is inside the verified entry boundary; the quotation remains bound to that entry.

The evaluator stores:

- `identity_verified`
- `attribution_verified`
- `source_passage_verified`
- Exact `original_quotation`
- `evaluation_provenance` containing passage, source URL, scholar, and narrator

A scholar name elsewhere on the page is not enough. A grade for another narrator is not enough.

## LLM and Schema-Provenance Handling

The LLM fallback no longer appends model-created narrator objects directly.

It:

1. Reads the model-suggested narrator name.
2. Runs `_extract_narrator_from_text` against the original source result.
3. Appends the deterministic result only if it establishes a bounded entry.

Shared eligibility additionally requires:

- `identity_basis` equal to `stable_source_entry_id` or `verified_entry_heading`.
- `identity_provenance.entry_identity`.
- A non-empty provenance passage matching the evidence excerpt.
- For reliability, evaluation provenance containing the same target narrator, scholar, source URL, and linked passage.

Thus setting verification booleans on a manually constructed schema object or LLM result is no longer sufficient.

## Tests

### New Phase 5A.1 tests

| Test | Failure scenario / expected result | Production path and outcome |
|---|---|---|
| 1 | Abu Hurairah is named, but the biography/reliability material belongs to Abu Qilaba; no Abu Hurairah record. | Calls `_extract_narrator_from_text` on combined content with old reliability markers; `None`. |
| 2 | Abu Hurairah and Abu Qilaba share a segment containing `مات`; no Abu Hurairah biography. | Calls `_extract_narrator_from_text`; no entry heading or matching structured entry, `None`. |
| 3 | Abu Hurairah appears in `أسماء الرواة`, followed by another narrator's biography; no record. | Calls `_extract_narrator_from_text`; list/header cannot establish an entry, `None`. |
| 4 | `ابن لهيعة` must not match `محمد بن لهيعة`; no record. | Calls `_extract_narrator_from_text` and complete-name comparison; `None`. |
| 5 | `ابن لهيعة` must not match `عبد الله بن لهيعة`; no record. | Calls `_extract_narrator_from_text`; `None`. |
| 6 | `ابن لهيعة` and `بن لهيعة` are supported complete two-token spellings; verified heading accepted. | Calls `_extract_narrator_from_text`; returns entry with `verified_entry_heading`. |
| 7 | Stable ID with the requested narrator and a matching explicit passage; verified record. | Calls `_extract_narrator_from_text` structured-payload path; accepted as `stable_source_entry_id`. |
| 8 | Stable ID for Abu Hurairah paired with Abu Qilaba passage; reject. | Calls `_extract_narrator_from_text` structured-payload path; `None`. |
| 9 | Scholar name elsewhere on page, grade in target entry but no scholar in entry; no evaluation. | Calls `_extract_narrator_from_text`; entry can be extracted, `scholarly_evaluations=[]`. |
| 10 | Combined passage contains another narrator's explicit weak evaluation; no requested narrator record/evaluation. | Calls `_extract_narrator_from_text`; no target entry heading, `None`. |
| 11 | Verified heading, target identity, recognized scholar/book, and judgment in same entry; evaluation created. | Calls `_extract_narrator_from_text`; evaluation provenance and flags populated from passage. |
| 12 | Model-style narrator object has all verification booleans true but source has no verified entry; reject. | Calls production `_extract_narrator_from_text` on the same source and `narrator_is_usable` on the model object; no deterministic record and unusable. This exercises the verifier and shared gate, but is not a full mocked `evidence_extractor_node`/LLM invocation. |
| 13 | Manually constructed object with verification booleans true but no verified entry provenance; unusable for both intents. | Calls shared `narrator_is_usable`; rejected for lookup and reliability. |
| 14 | Valid Abu Hurairah biography alongside cross-narrator passage; retain only verified biography. | Calls `_extract_narrator_from_text` on both passages; first record verified, second `None`. |
| 15 | PARTIAL state with only ineligible narrator evidence; abstain and do not render excerpt. | Calls `answer_generator_node`; returns no-result response. |
| 16 | PARTIAL state with eligible biography plus ineligible Abu Qilaba passage; render only valid biography. | Calls `answer_generator_node`; valid excerpt present, invalid excerpt absent. |

### Tests Known to Fail Against Phase 4

At least the following invalid-evidence tests would fail against the Phase 4 implementation:

- Test 2, combined Abu Hurairah/Abu Qilaba `مات` passage.
- Test 3, narrator list followed by another narrator's biography.
- Test 9, page-wide scholar name combined with target-window grade.
- Test 10, cross-narrator scholarly evaluation.
- Test 13, manually constructed all-true verification flags.
- Test 15, PARTIAL with only ineligible evidence.
- Test 16, PARTIAL with valid and invalid records.

Test 1 also includes old reliability markers and is expected to expose Phase 4's partial-token/page-window association. Tests 2 and 3 include old-accepted reliability markers so they exercise the old extractor rather than passing only because their inputs lacked such markers. Test 9 includes an old-accepted grade pattern plus scholar text elsewhere on the page. These are expected Phase 4 failures based on the old implementation's token/window and page-wide attribution logic.

An existing integration expectation was corrected: short `ابن لهيعة` evidence for `عبد الله بن لهيعة` now abstains. This is a deliberate unsafe-overlap repair, not a weakened test.

## Compatibility

- Phase 5A.1 tests: 16 passed, 0 failed.
- Existing Phase 5A tests: 11 passed, 0 failed.
- Phase 3 regression suite: 17 passed, 0 failed.
- Full offline suite with mock providers: 89 passed, 0 failed.
- Skipped: 0.

No live Gemini or Tavily calls were made. No 110-query live evaluation was run.

## Remaining Limitations

- Explicit entry headings and source-entry structure are not available on every webpage.
- The implementation cannot prove a source claim that is not represented in structured metadata or a clear entry boundary.
- Biography/scholarly attribution remains conservative and may abstain from valid sources with ambiguous HTML or prose layout.
- The stable-ID path can only use fields explicitly supplied by a provider; it does not derive or invent IDs.
- The provenance checks prevent flag-only eligibility, but a malicious or incorrect provider can still supply internally consistent but false structured metadata.
- A clearly formatted but incorrectly labeled source heading cannot be independently checked against the source publisher's underlying record identity by this local parser.
