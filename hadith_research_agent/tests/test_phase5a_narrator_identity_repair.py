import hashlib
import unittest

from app.agents.answer_generator import answer_generator_node
from app.agents.evidence_evaluator import evidence_evaluator_node
from app.agents.evidence_extractor import _extract_narrator_from_text
from app.schemas.evidence import (
    EvaluationDecision,
    NarratorEvidence,
    NarratorEvaluationAttestation,
    NarratorSourceAttestation,
    RawSearchResult,
    ScholarlyNarratorEvaluation,
    TrustLevel,
)
from app.schemas.queries import QueryIntent
from app.services.evidence_quality import narrator_is_usable


def _result(content: str, title: str = "صفحة راوٍ آخر") -> RawSearchResult:
    return RawSearchResult(
        provider="classical_books",
        original_query="سؤال عن راو",
        title=title,
        url="https://shamela.ws/narrator/3667",
        domain="shamela.ws",
        retrieved_content=content,
        source_classification=None,
    )


def _identity_record(
    name: str = "أبو هريرة",
    *,
    identity_verified: bool = True,
    ambiguous: bool = False,
    biography_verified: bool = True,
    evaluation: bool = False,
) -> NarratorEvidence:
    evals = []
    if evaluation:
        evals.append(
            ScholarlyNarratorEvaluation(
                scholar_name="الذهبي",
                evaluation_original="ثقة",
                original_quotation="ثقة",
                book_title="ميزان الاعتدال",
                source_url="https://shamela.ws/narrator/3667",
                identity_verified=True,
                attribution_verified=True,
                source_passage_verified=True,
                identity_confidence=0.95,
                evaluation_provenance={
                    "passage": "ولد أبو هريرة وروى الحديث.",
                    "source_url": "https://shamela.ws/narrator/3667",
                    "scholar": "الذهبي",
                    "narrator": name,
                },
            )
        )
    record = NarratorEvidence(
        narrator_name_original=name,
        normalized_name="ابو هريرة",
        scholarly_evaluations=evals,
        biographical_source="المكتبة الشاملة",
        source_url="https://shamela.ws/narrator/3667",
        evidence_excerpt="ولد أبو هريرة وروى الحديث.",
        identity_confidence=0.95 if identity_verified else 0.85,
        ambiguous_identity=ambiguous,
        identity_verified=identity_verified,
        identity_basis="verified_entry_heading" if identity_verified else "",
        identity_provenance={
            "passage": "ولد أبو هريرة وروى الحديث.",
            "source_url": "https://shamela.ws/narrator/3667",
            "source_title": "صفحة الراوي",
            "entry_identity": name,
            "identity_basis": "verified_entry_heading",
        } if identity_verified else {},
        biography_verified=biography_verified,
        trust_level=TrustLevel.TIER_1,
    )
    if identity_verified:
        passage = "ولد أبو هريرة وروى الحديث."
        document = "أبو هريرة:\n" + passage
        source_hash = hashlib.sha256(document.encode("utf-8")).hexdigest()
        source_start = document.find(passage)
        record._narrator_attestation = NarratorSourceAttestation(
            document_hash=source_hash,
            document_content=document,
            source_url=record.source_url,
            passage_start=source_start,
            passage_end=source_start + len(passage),
            exact_passage=passage,
            entry_identity=name,
            identity_basis="verified_entry_heading",
            identity_subject_rule="deterministic_source_entry",
            biography_attested=biography_verified,
            biography_passage_start=source_start if biography_verified else None,
            biography_passage_end=source_start + len(passage) if biography_verified else None,
            biography_subject_rule="explicit_target_or_entry_local_fact" if biography_verified else "not_attested",
            evaluation_attestations=[],
        )
        for evaluation in evals:
            eval_start = document.find(passage)
            evaluation._evaluation_attestation = NarratorEvaluationAttestation(
                document_hash=source_hash,
                document_content=document,
                source_url=record.source_url,
                passage_start=eval_start,
                passage_end=eval_start + len(passage),
                exact_passage=passage,
                requested_narrator=name,
                actual_subject=name,
                scholar_or_book="الذهبي",
                subject_rule="explicit_named_subject",
            )
    return record


class TestPhase5ANarratorIdentity(unittest.IsolatedAsyncioTestCase):
    def test_1_abu_hurairah_abu_qilaba_false_association(self):
        content = (
            "ذكروا هريرة وأبي ثعلبة الخشني، ويقال لم يسمع منهم. "
            "قال ابن المديني: مات أبو قلابة بالشام."
        )
        ev = _extract_narrator_from_text(_result(content, "عبد الله بن زيد بن عمرو"), "أبو هريرة")
        self.assertIsNone(ev)

    def test_2_partial_name_is_not_verified(self):
        ev = _extract_narrator_from_text(
            _result("ذكر الخبر عن هريرة ثم مات أبو قلابة بالشام.", "هريرة"), "أبو هريرة"
        )
        self.assertIsNone(ev)

    def test_3_narrator_list_then_other_biography_is_not_assigned(self):
        ev = _extract_narrator_from_text(
            _result("قائمة الرواة: أبو هريرة، أنس بن مالك، ثم ولد أبو قلابة ومات بالشام.", "قائمة رواة"),
            "أبو هريرة",
        )
        self.assertIsNone(ev)

    def test_4_trusted_source_without_identity_is_unusable(self):
        ev = _identity_record(identity_verified=False)
        self.assertFalse(narrator_is_usable(ev, QueryIntent.NARRATOR_LOOKUP))

    async def test_5_verified_identity_without_biography_is_insufficient_lookup(self):
        ev = _identity_record(biography_verified=False)
        state = {
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "narrator_evidence": [ev],
            "extracted_evidence": [],
            "grading_opinions": [],
        }
        result = await evidence_evaluator_node(state)
        self.assertEqual(result["evaluation_status"], EvaluationDecision.INSUFFICIENT)

    async def test_6_biography_without_reliability_is_insufficient(self):
        ev = _identity_record(evaluation=False)
        state = {
            "query_intent": QueryIntent.NARRATOR_RELIABILITY,
            "narrator_evidence": [ev],
            "extracted_evidence": [],
            "grading_opinions": [],
        }
        result = await evidence_evaluator_node(state)
        self.assertEqual(result["evaluation_status"], EvaluationDecision.INSUFFICIENT)

    async def test_7_evaluation_for_other_narrator_is_not_usable(self):
        ev = _identity_record(evaluation=True)
        ev.scholarly_evaluations[0].identity_verified = False
        state = {
            "query_intent": QueryIntent.NARRATOR_RELIABILITY,
            "narrator_evidence": [ev],
            "extracted_evidence": [],
            "grading_opinions": [],
        }
        result = await evidence_evaluator_node(state)
        self.assertEqual(result["evaluation_status"], EvaluationDecision.INSUFFICIENT)

    async def test_8_valid_reliability_evidence_is_sufficient(self):
        ev = _identity_record(evaluation=True)
        state = {
            "query_intent": QueryIntent.NARRATOR_RELIABILITY,
            "narrator_evidence": [ev],
            "extracted_evidence": [],
            "grading_opinions": [],
        }
        result = await evidence_evaluator_node(state)
        self.assertEqual(result["evaluation_status"], EvaluationDecision.SUFFICIENT)
        self.assertTrue(result["evaluation_result"].attribution_verified)

    async def test_9_partial_answer_does_not_render_unverified_passage(self):
        ev = _identity_record(identity_verified=False)
        ev.narrator_name_original = "أبو قلابة"
        ev.evidence_excerpt = "قال ابن المديني: مات أبو قلابة بالشام."
        state = {
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.PARTIAL,
            "narrator_evidence": [ev],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["identity unverified"],
        }
        answer = await answer_generator_node(state)
        self.assertNotIn("مات أبو قلابة", answer["final_answer"])
        self.assertIn("لم أتمكن", answer["final_answer"])

    async def test_10_mixed_records_render_only_valid_biography(self):
        valid = _identity_record()
        invalid = _identity_record(identity_verified=False)
        invalid.narrator_name_original = "أبو قلابة"
        invalid.evidence_excerpt = "مات أبو قلابة بالشام."
        state = {
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.PARTIAL,
            "narrator_evidence": [valid, invalid],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["one record unverified"],
        }
        answer = await answer_generator_node(state)
        self.assertIn("ولد أبو هريرة", answer["final_answer"])
        self.assertNotIn("مات أبو قلابة", answer["final_answer"])

    async def test_11_no_eligible_records_abstain(self):
        ev = _identity_record(identity_verified=False)
        state = {
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.INSUFFICIENT,
            "narrator_evidence": [ev],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
        }
        answer = await answer_generator_node(state)
        self.assertIn("لم أتمكن", answer["final_answer"])


if __name__ == "__main__":
    unittest.main()
