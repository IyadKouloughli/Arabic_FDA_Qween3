import asyncio
import unittest
from unittest.mock import patch

import app.agents.evidence_extractor as extractor
from app.agents.answer_generator import answer_generator_node
from app.agents.evidence_evaluator import evidence_evaluator_node
from app.agents.evidence_extractor import _extract_narrator_from_text
from app.schemas.evidence import (
    EvaluationDecision,
    NarratorEvidence,
    RawSearchResult,
    ScholarlyNarratorEvaluation,
    SourceCategory,
    SourceRegistryEntry,
    TrustLevel,
)
from app.schemas.queries import ExtractedEntities, QueryIntent
from app.services.evidence_quality import narrator_is_usable, narrator_evaluation_is_usable


TIER2 = SourceRegistryEntry(
    name="المكتبة الشاملة",
    domain="shamela.ws",
    source_category=SourceCategory.CLASSICAL_LIBRARY,
    trust_level=TrustLevel.TIER_2,
    access_method="web",
    api_availability="none",
)


def _result(content: str, payload=None) -> RawSearchResult:
    return RawSearchResult(
        provider="classical_books",
        original_query="narrator",
        title="entry",
        url="https://shamela.ws/narrator/3667",
        domain="shamela.ws",
        retrieved_content=content,
        structured_payload=payload,
        source_classification=TIER2,
    )


def _fabricated_record() -> NarratorEvidence:
    passage = "ولد أبو هريرة وروى الحديث."
    evaluation = ScholarlyNarratorEvaluation(
        scholar_name="الذهبي",
        evaluation_original="ثقة",
        original_quotation=passage,
        book_title="ميزان الاعتدال",
        source_url="https://shamela.ws/narrator/3667",
        identity_verified=True,
        attribution_verified=True,
        source_passage_verified=True,
        identity_confidence=1.0,
        evaluation_provenance={
            "passage": passage,
            "source_url": "https://shamela.ws/narrator/3667",
            "scholar": "الذهبي",
            "narrator": "أبو هريرة",
            "actual_subject": "أبو هريرة",
        },
    )
    return NarratorEvidence(
        narrator_name_original="أبو هريرة",
        normalized_name="ابو هريرة",
        biographical_source="المكتبة الشاملة",
        source_url="https://shamela.ws/narrator/3667",
        evidence_excerpt=passage,
        identity_confidence=1.0,
        ambiguous_identity=False,
        identity_verified=True,
        identity_basis="verified_entry_heading",
        identity_provenance={
            "passage": passage,
            "entry_identity": "أبو هريرة",
            "source_url": "https://shamela.ws/narrator/3667",
        },
        biography_verified=True,
        trust_level=TrustLevel.TIER_2,
        scholarly_evaluations=[evaluation],
    )


class TestPhase5A12NarratorSecurity(unittest.IsolatedAsyncioTestCase):
    async def test_1_fully_fabricated_provenance_rejected_everywhere(self):
        record = _fabricated_record()
        self.assertFalse(narrator_is_usable(record, QueryIntent.NARRATOR_LOOKUP))
        self.assertFalse(narrator_is_usable(record, QueryIntent.NARRATOR_RELIABILITY))
        state = {
            "query_intent": QueryIntent.NARRATOR_RELIABILITY,
            "narrator_evidence": [record],
            "extracted_evidence": [],
            "grading_opinions": [],
        }
        result = await evidence_evaluator_node(state)
        self.assertNotEqual(result["evaluation_status"], EvaluationDecision.SUFFICIENT)
        answer = await answer_generator_node({
            "query_intent": QueryIntent.NARRATOR_RELIABILITY,
            "query_language": "ar",
            "evaluation_status": result["evaluation_status"],
            "narrator_evidence": [record],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["fabricated provenance"],
        })
        self.assertNotIn("ولد أبو هريرة", answer["final_answer"])

    def test_2_legitimate_deterministic_biography_remains_eligible(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nولد أبو هريرة وروى الحديث."),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertTrue(record._narrator_attestation is not None)
        self.assertTrue(narrator_is_usable(record, QueryIntent.NARRATOR_LOOKUP))

    def test_3_fabricated_reliability_provenance_rejected(self):
        record = _fabricated_record()
        self.assertFalse(narrator_evaluation_is_usable(
            record,
            record.scholarly_evaluations[0],
        ))

    def test_4_lineage_belongs_to_abdullah_luhayea(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nنسبه عبد الله بن لهيعة"),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertFalse(record.biography_verified)
        self.assertFalse(narrator_is_usable(record, QueryIntent.NARRATOR_LOOKUP))

    def test_5_death_belongs_to_abu_qilabah(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nمات أبو قلابة بالشام"),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertFalse(record.biography_verified)

    def test_6_other_narrator_reliability_marker_rejected(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nوكان عبد الله بن لهيعة ثقة"),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertFalse(record.biography_verified)

    def test_7_explicitly_linked_biography_accepted(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nهو عبد الرحمن بن صخر، وله رواية عن النبي"),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertTrue(record.biography_verified)

    def test_8_cross_person_evaluation_target_first_rejected(self):
        record = _extract_narrator_from_text(
            _result(
                "أبو هريرة:\nأبو هريرة رضي الله عنه وذكر عبد الله بن لهيعة، "
                "قال الذهبي في ميزان الاعتدال: ضعيف."
            ),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertEqual(record.scholarly_evaluations, [])

    def test_9_cross_person_evaluation_other_first_rejected(self):
        record = _extract_narrator_from_text(
            _result(
                "أبو هريرة:\nعبد الله بن لهيعة قال الذهبي في ميزان الاعتدال ضعيف. "
                "ثم ذكر أبو هريرة رضي الله عنه."
            ),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertEqual(record.scholarly_evaluations, [])

    def test_10_explicit_target_evaluation_accepted(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nقال الذهبي في أبي هريرة: ثقة."),
            "أبو هريرة",
        )
        self.assertIsNotNone(record)
        self.assertTrue(record.scholarly_evaluations)

    def test_11_ambiguous_two_narrator_evaluation_rejected(self):
        record = _extract_narrator_from_text(
            _result(
                "أبو هريرة وعبد الله بن لهيعة:\nقال الذهبي: ضعيف."
            ),
            "أبو هريرة",
        )
        self.assertIsNone(record)

    def test_12_separate_evaluations_assigned_separately(self):
        text = (
            "أبو هريرة:\nقال الذهبي في أبي هريرة: ثقة.\n"
            "عبد الله بن لهيعة:\nقال الذهبي في عبد الله بن لهيعة: ضعيف."
        )
        abu_hurairah = _extract_narrator_from_text(_result(text), "أبو هريرة")
        abdullah = _extract_narrator_from_text(_result(text), "عبد الله بن لهيعة")
        if abu_hurairah:
            for evaluation in abu_hurairah.scholarly_evaluations:
                self.assertEqual(evaluation.evaluation_provenance.get("actual_subject"), "أبو هريرة")
        if abdullah:
            for evaluation in abdullah.scholarly_evaluations:
                self.assertEqual(evaluation.evaluation_provenance.get("actual_subject"), "عبد الله بن لهيعة")

    def test_13_stable_id_multi_person_passage_does_not_validate_other_facts(self):
        record = _extract_narrator_from_text(
            _result(
                "أبو هريرة وعبد الله بن لهيعة\nمات أبو قلابة بالشام.",
                payload={
                    "narrator_name": "أبو هريرة",
                    "narrator_id": "3667",
                    "narrator_entry_passage": "أبو هريرة وعبد الله بن لهيعة\nمات أبو قلابة بالشام.",
                },
            ),
            "أبو هريرة",
        )
        self.assertTrue(record is None or not record.biography_verified)
        if record:
            self.assertFalse(narrator_is_usable(record, QueryIntent.NARRATOR_LOOKUP))

    async def test_14_complete_llm_node_fabricated_narrator_rejected(self):
        raw = _result("أبو هريرة:\nولد أبو هريرة وروى الحديث.")
        model_record = _fabricated_record()
        bundle = extractor.LLMExtractedBundle(narrators=[model_record])

        async def invoke(*args, **kwargs):
            return bundle

        state = {
            "query_intent": QueryIntent.GENERAL_HADITH_QUESTION,
            "extracted_entities": ExtractedEntities(),
            "search_results": [raw],
            "execution_budget": {"model_calls_used": 0, "max_model_calls": 12},
            "user_query": "narrator",
        }
        with patch.object(extractor, "get_chat_model", return_value=object()), patch.object(
            extractor,
            "invoke_structured",
            new=invoke,
        ):
            extracted = await extractor.evidence_extractor_node(state)

        records = extracted["narrator_evidence"]
        self.assertTrue(records)
        for record in records:
            self.assertIsNotNone(getattr(record, "_narrator_attestation", None))
            self.assertFalse(
                record.identity_basis == "llm_claim"
                or record.source_url == "https://evil.example"
            )

    async def test_15_mixed_valid_invalid_render_only_valid(self):
        valid = _extract_narrator_from_text(
            _result("أبو هريرة:\nولد أبو هريرة وروى الحديث."),
            "أبو هريرة",
        )
        invalid = _fabricated_record()
        invalid.narrator_name_original = "أبو قلابة"
        invalid.evidence_excerpt = "مات أبو قلابة بالشام"
        answer = await answer_generator_node({
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.PARTIAL,
            "narrator_evidence": [valid, invalid],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["mixed records"],
        })
        self.assertIn("ولد أبو هريرة", answer["final_answer"])
        self.assertNotIn("مات أبو قلابة", answer["final_answer"])

    async def test_16_valid_biography_invalid_evaluation_filters_evaluation(self):
        record = _extract_narrator_from_text(
            _result("أبو هريرة:\nولد أبو هريرة وروى الحديث."),
            "أبو هريرة",
        )
        record.scholarly_evaluations = [
            ScholarlyNarratorEvaluation(
                scholar_name="الذهبي",
                evaluation_original="ضعيف",
                original_quotation="عبد الله بن لهيعة ضعيف",
                book_title="ميزان الاعتدال",
                identity_verified=True,
                attribution_verified=True,
                source_passage_verified=True,
            )
        ]
        answer = await answer_generator_node({
            "query_intent": QueryIntent.NARRATOR_RELIABILITY,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.PARTIAL,
            "narrator_evidence": [record],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["invalid evaluation"],
        })
        self.assertNotIn("ضعيف", answer["final_answer"])

    async def test_17_invalid_provenance_evaluator_abstains(self):
        record = _fabricated_record()
        result = await evidence_evaluator_node({
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "narrator_evidence": [record],
            "extracted_evidence": [],
            "grading_opinions": [],
        })
        self.assertEqual(result["evaluation_status"], EvaluationDecision.INSUFFICIENT)

    async def test_18_invalid_provenance_answer_abstains(self):
        record = _fabricated_record()
        answer = await answer_generator_node({
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.INSUFFICIENT,
            "narrator_evidence": [record],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
        })
        self.assertIn("لم أتمكن", answer["final_answer"])
        self.assertNotIn("ولد أبو هريرة", answer["final_answer"])


if __name__ == "__main__":
    unittest.main()
