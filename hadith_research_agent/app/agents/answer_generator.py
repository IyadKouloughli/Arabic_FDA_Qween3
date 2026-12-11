"""Answer Generator node: produces strictly grounded, evidence-based answers."""

from typing import List

from app.graph.state import HadithResearchState
from app.schemas.answers import Citation
from app.schemas.evidence import (
    AttributionCategory,
    ContradictionRecord,
    EvaluationDecision,
    GradingEvidence,
    HadithAssociationStatus,
    HadithEvidence,
    NarratorEvidence,
    TrustLevel,
)
from app.schemas.queries import QueryIntent
from app.services.arabic_normalization import normalize_arabic
from app.services.citation_manager import build_citations
from app.services.evidence_quality import (
    grading_is_usable,
    hadith_is_usable,
    narrator_evaluation_is_usable,
    narrator_is_usable,
)
from app.services.logging_utils import get_logger

logger = get_logger(__name__)

NO_RESULT_AR = (
    "لم أتمكن من العثور على معلومات موثوقة وكافية حول هذا الحديث في المصادر التي بحثت فيها. وهذا لا يثبت عدم وجوده."
)
NO_RESULT_EN = (
    "I could not find sufficient reliable evidence in the sources searched. This does not establish that the Hadith or information does not exist."
)


def _format_citations(citations: List[Citation], lang: str) -> str:
    if not citations:
        return ""
    header = "\n\n**المصادر والمراجع:**" if lang == "ar" else "\n\n**Sources & References:**"
    lines = [header]
    for c in citations:
        ref = f" ({c.reference})" if c.reference else ""
        lines.append(f"[{c.index}] {c.source_name}{ref} — {c.url}")
    return "\n".join(lines)


def _format_attribution_label(g: GradingEvidence, lang: str) -> str:
    if g.attribution_category == AttributionCategory.NAMED_SCHOLAR and g.grading_authority:
        return g.grading_authority
    if g.attribution_category in (
        AttributionCategory.PUBLISHER_ATTRIBUTION,
        AttributionCategory.PLATFORM_ATTRIBUTION,
    ):
        pub = g.publisher_or_platform or g.grading_source
        return (
            f"نسبة ناشر/منصة ({pub}) — اسم المحدث غير محدد"
            if lang == "ar"
            else f"Publisher/Platform ({pub}) — scholar unnamed"
        )
    return "غير منسوب لمحدث محدد" if lang == "ar" else "Scholar unknown"


async def answer_generator_node(state: HadithResearchState) -> dict:
    """LangGraph node 7: Generate final traceable answer strictly from validated evidence."""
    lang = state.get("query_language", "ar")
    intent = state.get("query_intent", QueryIntent.GENERAL_HADITH_QUESTION)
    status = state.get("evaluation_status", EvaluationDecision.INSUFFICIENT)
    hadiths: List[HadithEvidence] = [
        h for h in state.get("extracted_evidence", []) if hadith_is_usable(h)
    ]
    match_order = {
        "EXACT": 7,
        "NORMALIZED_EXACT": 6,
        "HIGH_CONFIDENCE": 5,
        "PARTIAL": 4,
        "SIMILAR": 2,
        "WEAK": 1,
        "UNCERTAIN": 0,
        "NO_MATCH": 0,
    }
    hadiths.sort(
        key=lambda h: (
            match_order[h.text_match_type.value],
            int(h.provenance_verified),
            int(bool(h.field_provenance)),
            int(h.trust_level != TrustLevel.TIER_3),
            len(h.evidence_excerpt),
        ),
        reverse=True,
    )
    gradings: List[GradingEvidence] = [
        g
        for g in state.get("grading_opinions", [])
        if grading_is_usable(g)
    ]
    narrators: List[NarratorEvidence] = [
        n
        for n in state.get("narrator_evidence", [])
        if narrator_is_usable(n, intent)
    ]
    contradictions: List[ContradictionRecord] = state.get("contradictions", [])

    if state.get("needs_clarification") and state.get("clarification_question"):
        return {
            "final_answer": state["clarification_question"],
            "citations": [],
            "answer_generation_mode": "deterministic_fallback",
        }

    citations = build_citations(hadiths, gradings, narrators)
    logger.info(
        "Answer generation mode=deterministic_fallback; eligible_hadiths=%d eligible_gradings=%d eligible_narrators=%d",
        len(hadiths),
        len(gradings),
        len(narrators),
    )

    if status in (EvaluationDecision.INSUFFICIENT, EvaluationDecision.INVALID) or (
        not hadiths and not gradings and not narrators
    ):
        msg = NO_RESULT_AR if lang == "ar" else NO_RESULT_EN
        return {
            "final_answer": msg,
            "citations": citations,
            "answer_generation_mode": "deterministic_fallback",
        }

    sections: List[str] = []

    if status == EvaluationDecision.PARTIAL:
        missing_notes = "; ".join(state.get("missing_information", []))
        sections.append(
            f"⚠️ تنبيه: الأدلة المتوفرة جزئية ({missing_notes})."
            if lang == "ar"
            else f"⚠️ Note: Available evidence is partial ({missing_notes})."
        )

    if intent in (QueryIntent.NARRATOR_LOOKUP, QueryIntent.NARRATOR_RELIABILITY) and narrators:
        for n in narrators:
            if lang == "ar":
                sections.append(f"**الراوي:** {n.narrator_name_original}")
                if n.kunyah:
                    sections.append(f"**الكنية:** {n.kunyah}")
                if n.lineage:
                    sections.append(f"**النسب:** {n.lineage}")
                eligible_evaluations = [
                    ev
                    for ev in n.scholarly_evaluations
                    if narrator_evaluation_is_usable(n, ev)
                ]
                if eligible_evaluations:
                    sections.append("**أقوال العلماء في الجرح والتعديل:**")
                    for ev in eligible_evaluations:
                        loc = ""
                        if ev.volume or ev.page:
                            loc = f" (ج {ev.volume or '؟'} ص {ev.page or '؟'})"
                        sections.append(
                            f"- {ev.scholar_name}: {ev.evaluation_original} — المصدر: {ev.book_title}{loc}"
                        )
                elif intent == QueryIntent.NARRATOR_LOOKUP and n.biography_verified:
                    sections.append(f"**مقتطف من المصدر:** {n.evidence_excerpt}")
            else:
                sections.append(f"**Narrator:** {n.narrator_name_original}")
                eligible_evaluations = [
                    ev
                    for ev in n.scholarly_evaluations
                    if narrator_evaluation_is_usable(n, ev)
                ]
                if eligible_evaluations:
                    sections.append("**Scholarly Evaluations:**")
                    for ev in eligible_evaluations:
                        sections.append(f"- {ev.scholar_name}: {ev.evaluation_original} (Source: {ev.book_title})")
    else:
        if hadiths:
            primary = hadiths[0]
            text_citation = next(
                (
                    c
                    for c in citations
                    if c.url == primary.source_url and c.claim_type == "hadith_text"
                ),
                None,
            )
            text_marker = f" [{text_citation.index}]" if text_citation else ""
            if lang == "ar":
                sections.append(f"**نص الحديث:**\n{primary.hadith_text}{text_marker}")
                if primary.narrator and "narrator" in primary.field_provenance:
                    sections.append(f"**الراوي:** {primary.narrator}")
                if primary.collection and "collection" in primary.field_provenance:
                    sections.append(f"**المصدر/الكتاب:** {primary.collection}")
                if primary.hadith_reference and "hadith_reference" in primary.field_provenance:
                    sections.append(f"**المرجع/الرقم:** {primary.hadith_reference}")
            else:
                sections.append(f"**Hadith Text:**\n{primary.hadith_text}{text_marker}")
                if primary.narrator and "narrator" in primary.field_provenance:
                    sections.append(f"**Narrator:** {primary.narrator}")
                if primary.collection and "collection" in primary.field_provenance:
                    sections.append(f"**Collection:** {primary.collection}")
                if primary.hadith_reference and "hadith_reference" in primary.field_provenance:
                    sections.append(f"**Reference:** {primary.hadith_reference}")

        if gradings:
            sections.append(
                "\n**أقوال المحدثين في درجة الحديث:**"
                if lang == "ar"
                else "\n**Scholarly Gradings:**"
            )
            seen_scholar_grade = set()
            for g in gradings:
                label = _format_attribution_label(g, lang)
                dedup_key = (normalize_arabic(label), normalize_arabic(g.grade_original))
                copy_note = (
                    " (نسخة مكررة لنفس الحكم)"
                    if (dedup_key in seen_scholar_grade and lang == "ar")
                    else (" (duplicate copy of same judgment)" if dedup_key in seen_scholar_grade else "")
                )
                seen_scholar_grade.add(dedup_key)
                scope_note = f" [{g.grading_scope.value} | {g.hadith_association_status.value}]"
                ref_note = f" | {g.source_reference}" if g.source_reference else ""
                grading_citation = next(
                    (
                        c
                        for c in citations
                        if c.url == g.source_url and c.claim_type == "grading"
                    ),
                    None,
                )
                grading_marker = f" [{grading_citation.index}]" if grading_citation else ""
                sections.append(
                    f"- **{label}**: {g.grade_original}{grading_marker}{scope_note}{copy_note} "
                    f"({'المصدر' if lang == 'ar' else 'Source'}: {g.grading_source}{ref_note} — {g.source_url})"
                )
        elif intent == QueryIntent.HADITH_GRADING:
            sections.append(
                "\nلم يُعثر على حكم صريح منسوب لمحدث في المصادر الموثوقة التي تم فحصها."
                if lang == "ar"
                else "\nNo explicit attributed scholarly grading was found in the inspected trusted sources."
            )

    if contradictions:
        sections.append(
            "\n**تنبيه حول اختلاف أقوال العلماء:**"
            if lang == "ar"
            else "\n**Scholarly Disagreement Noted:**"
        )
        for c in contradictions:
            sections.append(f"- {c.topic}: {c.description}")
            for pos in c.positions:
                sections.append(f"  * {pos}")

    answer_text = "\n".join(sections) + _format_citations(citations, lang)
    return {
        "final_answer": answer_text,
        "citations": citations,
        "answer_generation_mode": "deterministic_fallback",
    }
