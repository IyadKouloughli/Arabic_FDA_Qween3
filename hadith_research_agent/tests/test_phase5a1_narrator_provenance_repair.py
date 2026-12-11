import unittest

from app.agents.answer_generator import answer_generator_node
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
from app.schemas.queries import QueryIntent
from app.services.evidence_quality import narrator_is_usable


TIER2_SHAMELA = SourceRegistryEntry(
    name="المكتبة الشاملة",
    domain="shamela.ws",
    source_category=SourceCategory.CLASSICAL_LIBRARY,
    trust_level=TrustLevel.TIER_2,
    access_method="web",
    api_availability="none",
)


def _result(content: str, title: str = "صفحة راوٍ آخر", payload=None) -> RawSearchResult:
    return RawSearchResult(
        provider="classical_books",
        original_query="سؤال عن راو",
        title=title,
        url="https://shamela.ws/narrator/3667",
        domain="shamela.ws",
        retrieved_content=content,
        structured_payload=payload,
        source_classification=TIER2_SHAMELA,
    )


class TestPhase5A1NarratorProvenance(unittest.IsolatedAsyncioTestCase):
    def test_1_abu_hurairah_biography_belongs_to_abu_qilaba(self):
        ev = _extract_narrator_from_text(
            _result(
                "أبو هريرة ذكر خبراً في حديث، أما أبو قلابة فقد مات بالشام "
                "وكان ثقة روى عن فلان."
            ),
            "أبو هريرة",
        )
        self.assertIsNone(ev)

    def test_2_combined_segment_with_mata_does_not_verify(self):
        ev = _extract_narrator_from_text(
            _result(
                "أبو هريرة ذكر خبراً، ومات أبو قلابة بالشام، وهو ثقة روى عن فلان."
            ),
            "أبو هريرة",
        )
        self.assertIsNone(ev)

    def test_3_narrator_list_followed_by_other_biography(self):
        ev = _extract_narrator_from_text(
            _result(
                "أسماء الرواة:\nأبو هريرة، أنس بن مالك.\n"
                "ولد أبو قلابة ومات بالشام، وهو ثقة روى عن فلان."
            ),
            "أبو هريرة",
        )
        self.assertIsNone(ev)

    def test_4_ibn_luhayea_does_not_match_muhammad_bin_luhayea(self):
        ev = _extract_narrator_from_text(
            _result("ترجمة محمد بن لهيعة:\nصدوق خلط بعد احتراق كتبه."),
            "ابن لهيعة",
        )
        self.assertIsNone(ev)

    def test_5_ibn_luhayea_does_not_match_abdullah_bin_luhayea(self):
        ev = _extract_narrator_from_text(
            _result("ترجمة عبد الله بن لهيعة:\nصدوق خلط بعد احتراق كتبه."),
            "ابن لهيعة",
        )
        self.assertIsNone(ev)

    def test_6_legitimate_ibn_bin_spelling_variant_matches_complete_identity(self):
        ev = _extract_narrator_from_text(
            _result("ترجمة بن لهيعة:\nصدوق خلط بعد احتراق كتبه."),
            "ابن لهيعة",
        )
        self.assertIsNotNone(ev)
        self.assertEqual(ev.identity_basis, "verified_entry_heading")

    def test_7_stable_id_with_matching_entry_passage(self):
        ev = _extract_narrator_from_text(
            _result(
                "أبو هريرة\nولد أبو هريرة وروى الحديث.",
                payload={
                    "narrator_name": "أبو هريرة",
                    "narrator_id": "3667",
                    "narrator_entry_passage": "ولد أبو هريرة وروى الحديث.",
                },
            ),
            "أبو هريرة",
        )
        self.assertIsNotNone(ev)
        self.assertEqual(ev.identity_basis, "stable_source_entry_id")
        self.assertTrue(ev.identity_verified)

    def test_8_stable_id_with_unrelated_passage_is_rejected(self):
        ev = _extract_narrator_from_text(
            _result(
                "أبو قلابة\nمات أبو قلابة بالشام.",
                payload={
                    "narrator_name": "أبو هريرة",
                    "narrator_id": "3667",
                    "narrator_entry_passage": "مات أبو قلابة بالشام.",
                },
            ),
            "أبو هريرة",
        )
        self.assertIsNone(ev)

    def test_9_scholar_name_elsewhere_does_not_verify_attribution(self):
        ev = _extract_narrator_from_text(
            _result(
                "الذهبي\nأبو هريرة:\nثقة ثبت، روى عن فلان."
            ),
            "أبو هريرة",
        )
        self.assertIsNotNone(ev)
        self.assertEqual(ev.scholarly_evaluations, [])

    def test_10_evaluation_for_another_narrator_in_combined_passage_is_rejected(self):
        ev = _extract_narrator_from_text(
            _result(
                "أبو هريرة ذكر خبراً.\nقال الذهبي في ميزان الاعتدال: أبو قلابة ضعيف."
            ),
            "أبو هريرة",
        )
        self.assertIsNone(ev)

    def test_11_correct_evaluation_in_verified_entry(self):
        ev = _extract_narrator_from_text(
            _result(
                "أبو هريرة:\nفي تقريب التهذيب لابن حجر العسقلاني: صدوق خلط بعد احتراق كتبه."
            ),
            "أبو هريرة",
        )
        self.assertIsNotNone(ev)
        self.assertTrue(ev.scholarly_evaluations)
        evaluation = ev.scholarly_evaluations[0]
        self.assertTrue(evaluation.identity_verified)
        self.assertTrue(evaluation.attribution_verified)
        self.assertTrue(evaluation.source_passage_verified)

    def test_12_llm_flags_cannot_verify_narrator_without_entry_evidence(self):
        llm_record = NarratorEvidence(
            narrator_name_original="أبو هريرة",
            normalized_name="ابو هريرة",
            identity_verified=True,
            biography_verified=True,
            ambiguous_identity=False,
            identity_confidence=1.0,
            identity_basis="llm_claim",
            evidence_excerpt="مات أبو قلابة بالشام.",
            trust_level=TrustLevel.TIER_1,
        )
        deterministic = _extract_narrator_from_text(
            _result("أبو هريرة ذكر خبراً، ومات أبو قلابة بالشام."),
            llm_record.narrator_name_original,
        )
        self.assertIsNone(deterministic)
        self.assertFalse(narrator_is_usable(llm_record, QueryIntent.NARRATOR_LOOKUP))

    def test_13_manual_flags_cannot_establish_identity(self):
        record = NarratorEvidence(
            narrator_name_original="أبو هريرة",
            normalized_name="ابو هريرة",
            identity_verified=True,
            biography_verified=True,
            ambiguous_identity=False,
            identity_confidence=1.0,
            identity_basis="manual_true",
            evidence_excerpt="ولد أبو هريرة.",
            trust_level=TrustLevel.TIER_1,
        )
        record.scholarly_evaluations = [
            ScholarlyNarratorEvaluation(
                scholar_name="الذهبي",
                evaluation_original="ثقة",
                book_title="ميزان الاعتدال",
                identity_verified=True,
                attribution_verified=True,
                source_passage_verified=True,
            )
        ]
        self.assertFalse(narrator_is_usable(record, QueryIntent.NARRATOR_LOOKUP))
        self.assertFalse(narrator_is_usable(record, QueryIntent.NARRATOR_RELIABILITY))

    def test_14_valid_biography_with_invalid_cross_narrator_passage(self):
        valid = _extract_narrator_from_text(
            _result("أبو هريرة:\nولد أبو هريرة وروى الحديث."),
            "أبو هريرة",
        )
        invalid = _extract_narrator_from_text(
            _result("أبو هريرة ذكر خبراً، ومات أبو قلابة بالشام."),
            "أبو هريرة",
        )
        self.assertIsNotNone(valid)
        self.assertTrue(valid.biography_verified)
        self.assertIsNone(invalid)

    async def test_15_partial_with_only_ineligible_narrator_abstains(self):
        record = NarratorEvidence(
            narrator_name_original="أبو قلابة",
            normalized_name="ابو قلابة",
            evidence_excerpt="مات أبو قلابة بالشام.",
            trust_level=TrustLevel.TIER_2,
            identity_verified=False,
            biography_verified=True,
        )
        answer = await answer_generator_node({
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.PARTIAL,
            "narrator_evidence": [record],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["identity unverified"],
        })
        self.assertNotIn("مات أبو قلابة", answer["final_answer"])
        self.assertIn("لم أتمكن", answer["final_answer"])

    async def test_16_partial_with_valid_and_invalid_records_filters_invalid(self):
        valid = _extract_narrator_from_text(
            _result("أبو هريرة:\nولد أبو هريرة وروى الحديث."),
            "أبو هريرة",
        )
        invalid = NarratorEvidence(
            narrator_name_original="أبو قلابة",
            normalized_name="ابو قلابة",
            evidence_excerpt="مات أبو قلابة بالشام.",
            trust_level=TrustLevel.TIER_2,
            identity_verified=False,
            biography_verified=True,
        )
        answer = await answer_generator_node({
            "query_intent": QueryIntent.NARRATOR_LOOKUP,
            "query_language": "ar",
            "evaluation_status": EvaluationDecision.PARTIAL,
            "narrator_evidence": [valid, invalid],
            "extracted_evidence": [],
            "grading_opinions": [],
            "contradictions": [],
            "missing_information": ["one record unverified"],
        })
        self.assertIn("ولد أبو هريرة", answer["final_answer"])
        self.assertNotIn("مات أبو قلابة", answer["final_answer"])


if __name__ == "__main__":
    unittest.main()
