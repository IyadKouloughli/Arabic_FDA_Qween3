"""Evidence Evaluator node: verifies Hadith association, attribution, trust, and identity-grouped contradictions."""

from collections import defaultdict
from typing import Dict, List

from app.graph.state import HadithResearchState
from app.schemas.evidence import (
    AttributionCategory,
    ContradictionRecord,
    EvaluationDecision,
    EvaluationResult,
    GradingEvidence,
    HadithAssociationStatus,
    HadithEvidence,
    NarratorEvidence,
    TextMatchType,
    TrustLevel,
)
from app.schemas.queries import QueryIntent
from app.services.arabic_normalization import normalize_arabic
from app.services.evidence_quality import (
    grading_is_usable,
    hadith_is_usable,
    narrator_is_usable,
    strongest_match,
)

_TRUST_RANK = {
    TrustLevel.TIER_1: 3,
    TrustLevel.TIER_2: 2,
    TrustLevel.TIER_3: 1,
    TrustLevel.UNVERIFIED: 0,
}

_MATCH_ORDER = [
    TextMatchType.NO_MATCH,
    TextMatchType.UNCERTAIN,
    TextMatchType.WEAK,
    TextMatchType.SIMILAR,
    TextMatchType.PARTIAL,
    TextMatchType.HIGH_CONFIDENCE,
    TextMatchType.NORMALIZED_EXACT,
    TextMatchType.EXACT,
]


def _grade_polarity(grade: str) -> str:
    norm = normalize_arabic(grade)
    low = grade.lower()
    if any(k in norm for k in ["موضوع", "باطل", "كذب", "لا اصل له"]) or "fabricated" in low or "mawdu" in low:
        return "FABRICATED"
    if any(k in norm for k in ["ضعيف", "منكر", "واهي", "متروك"]) or "daif" in low or "weak" in low:
        return "WEAK"
    if any(k in norm for k in ["صحيح", "متفق عليه", "حسن"]) or "sahih" in low or "hasan" in low:
        return "AUTHENTIC_OR_GOOD"
    return "OTHER"


def _detect_grading_contradictions(gradings: List[GradingEvidence]) -> List[ContradictionRecord]:
    """Group gradings by resolved Hadith identity before comparing polarities."""
    valid = [
        g
        for g in gradings
        if grading_is_usable(g) and g.resolved_hadith_key
    ]
    if len(valid) < 2:
        return []

    by_hadith: Dict[str, List[GradingEvidence]] = defaultdict(list)
    for g in valid:
        key = g.resolved_hadith_key
        by_hadith[key].append(g)

    contradictions: List[ContradictionRecord] = []
    for key, group in by_hadith.items():
        if len(group) < 2:
            continue
        polarities: Dict[str, List[str]] = {}
        for g in group:
            pol = _grade_polarity(g.grade_original)
            if pol == "OTHER":
                continue
            who = g.grading_authority or g.publisher_or_platform or g.grading_scholar
            polarities.setdefault(pol, []).append(f"{who}: {g.grade_original} ({g.grading_source})")
        if len(polarities) > 1:
            positions = [item for grp in polarities.values() for item in grp]
            contradictions.append(
                ContradictionRecord(
                    topic=f"Scholarly Grading Disagreement ({key[:40]})",
                    description="Different scholars report conflicting authenticity grades for the same Hadith.",
                    positions=positions,
                )
            )
    return contradictions


def _detect_narrator_contradictions(narrators: List[NarratorEvidence]) -> List[ContradictionRecord]:
    """Group narrator evaluations by normalized narrator identity before comparing."""
    narrators = [
        n
        for n in narrators
        if narrator_is_usable(n, QueryIntent.NARRATOR_RELIABILITY)
    ]
    if not narrators:
        return []
    by_narrator: Dict[str, List[NarratorEvidence]] = defaultdict(list)
    for n in narrators:
        by_narrator[n.normalized_name].append(n)

    contradictions: List[ContradictionRecord] = []
    for norm_name, group in by_narrator.items():
        evals = [e for n in group for e in n.scholarly_evaluations]
        if len(evals) < 2:
            continue
        pos_set = set()
        positions = []
        for e in evals:
            norm = normalize_arabic(e.evaluation_original)
            if any(k in norm for k in ["ثقه", "صدوق", "لا باس به"]):
                pos_set.add("RELIABLE")
            elif any(k in norm for k in ["ضعيف", "كذاب", "متروك"]):
                pos_set.add("WEAK")
            positions.append(f"{e.scholar_name} ({e.book_title}): {e.evaluation_original}")
        if len(pos_set) > 1:
            contradictions.append(
                ContradictionRecord(
                    topic=f"Narrator Reliability Disagreement ({norm_name})",
                    description="Classical scholars differ on this narrator's reliability.",
                    positions=positions,
                )
            )
    return contradictions


def _count_unique_scholar_opinions(gradings: List[GradingEvidence]) -> int:
    """Count distinct (scholar, grade) pairs so repeated copies across sites are not double-counted."""
    seen = set()
    for g in gradings:
        who = normalize_arabic(g.grading_authority or g.publisher_or_platform or g.grading_scholar)
        grade = normalize_arabic(g.grade_original)
        seen.add((who, grade))
    return len(seen)


async def evidence_evaluator_node(state: HadithResearchState) -> dict:
    """LangGraph node 5: Evaluate retrieved evidence against strict verification criteria."""
    intent = state.get("query_intent", QueryIntent.GENERAL_HADITH_QUESTION)
    hadiths: List[HadithEvidence] = state.get("extracted_evidence", [])
    raw_gradings: List[GradingEvidence] = state.get("grading_opinions", [])
    narrators: List[NarratorEvidence] = state.get("narrator_evidence", [])

    # Reject MISMATCH gradings from acceptance
    associated_gradings = [
        g for g in raw_gradings if g.hadith_association_status != HadithAssociationStatus.MISMATCH
    ]

    all_trusts = (
        [h.trust_level for h in hadiths]
        + [g.trust_level for g in associated_gradings]
        + [n.trust_level for n in narrators]
    )
    highest_trust = max(all_trusts, key=lambda t: _TRUST_RANK[t]) if all_trusts else TrustLevel.UNVERIFIED

    best_match = strongest_match(hadiths)

    contradictions = _detect_grading_contradictions(associated_gradings) + _detect_narrator_contradictions(narrators)
    missing: List[str] = []

    attribution_verified = any(grading_is_usable(g) for g in associated_gradings) or any(
        narrator_is_usable(n, QueryIntent.NARRATOR_RELIABILITY)
        for n in narrators
    )
    reference_verified = any(
        bool(h.hadith_reference or h.collection)
        and bool({"hadith_reference", "collection"} & set(h.field_provenance))
        for h in hadiths
    )

    decision = EvaluationDecision.INSUFFICIENT
    relevance_passed = False

    if intent in (QueryIntent.NARRATOR_LOOKUP, QueryIntent.NARRATOR_RELIABILITY):
        identity_records = [
            n for n in narrators
            if n.identity_verified
            and not n.ambiguous_identity
            and n.trust_level in (TrustLevel.TIER_1, TrustLevel.TIER_2, TrustLevel.TIER_3)
        ]
        ambiguous_records = [n for n in narrators if n.ambiguous_identity or not n.identity_verified]

        if ambiguous_records and not identity_records:
            relevance_passed = True
            missing.append("Narrator identity is unverified or ambiguous; no source entry establishes the requested person.")
            decision = EvaluationDecision.INSUFFICIENT
        elif not identity_records:
            missing.append("No reliable source entry establishes the requested narrator's identity.")
            decision = EvaluationDecision.INSUFFICIENT
        elif contradictions:
            relevance_passed = True
            decision = EvaluationDecision.CONFLICTING
        elif intent == QueryIntent.NARRATOR_LOOKUP:
            eligible_lookup = [
                n for n in identity_records
                if narrator_is_usable(n, QueryIntent.NARRATOR_LOOKUP)
            ]
            if eligible_lookup:
                relevance_passed = True
                decision = EvaluationDecision.SUFFICIENT
            else:
                missing.append("Narrator identity is established, but the source does not provide verified biographical facts.")
                decision = EvaluationDecision.INSUFFICIENT
        else:
            eligible_reliability = [
                n for n in identity_records
                if narrator_is_usable(n, QueryIntent.NARRATOR_RELIABILITY)
            ]
            if eligible_reliability:
                relevance_passed = True
                decision = EvaluationDecision.SUFFICIENT
            else:
                missing.append("Narrator identity is established, but no explicit attributable scholarly reliability evaluation is supported.")
                decision = EvaluationDecision.INSUFFICIENT

    elif intent == QueryIntent.HADITH_GRADING:
        trusted_gradings = [
            g
            for g in associated_gradings
            if g.trust_level in (TrustLevel.TIER_1, TrustLevel.TIER_2, TrustLevel.TIER_3)
        ]
        verified_gradings = [g for g in trusted_gradings if grading_is_usable(g)]
        probable_gradings = [
            g for g in trusted_gradings if g.hadith_association_status == HadithAssociationStatus.PROBABLE_MATCH
        ]

        if not trusted_gradings:
            if raw_gradings and not associated_gradings:
                missing.append("Retrieved grading belongs to a different Hadith (MISMATCH rejected).")
                decision = EvaluationDecision.INSUFFICIENT
            elif hadiths and highest_trust != TrustLevel.UNVERIFIED:
                relevance_passed = True
                missing.append("Hadith text found, but attributed scholarly grading is missing.")
                decision = EvaluationDecision.PARTIAL
            else:
                missing.append("No trusted grading evidence from Tier 1/2/3 sources.")
                decision = EvaluationDecision.INSUFFICIENT
        elif contradictions:
            relevance_passed = True
            decision = EvaluationDecision.CONFLICTING
        elif not verified_gradings:
            relevance_passed = True
            if probable_gradings:
                missing.append("Hadith association is probable rather than verified exact match.")
            else:
                missing.append("Grading could not be confidently associated with the requested Hadith.")
            decision = EvaluationDecision.PARTIAL
        elif not attribution_verified:
            relevance_passed = True
            missing.append("Grading found with publisher/unknown attribution rather than a named scholar.")
            decision = EvaluationDecision.PARTIAL
        else:
            relevance_passed = True
            decision = EvaluationDecision.SUFFICIENT

    else:
        usable_hadiths = [h for h in hadiths if hadith_is_usable(h)]
        if not usable_hadiths:
            if hadiths:
                missing.append("Retrieved Hadith candidates lack coherent passage-level support.")
                decision = EvaluationDecision.PARTIAL
            else:
                missing.append("No matching Hadith found in trusted Tier 1/2/3 sources.")
                decision = EvaluationDecision.INSUFFICIENT
        elif intent == QueryIntent.HADITH_REFERENCE_LOOKUP and not any(
            h.hadith_reference or h.collection for h in usable_hadiths
        ):
            relevance_passed = True
            missing.append("Hadith wording found, but collection or reference is not supported.")
            decision = EvaluationDecision.PARTIAL
        elif intent == QueryIntent.HADITH_VARIANTS and len(usable_hadiths) < 2:
            relevance_passed = True
            missing.append("Fewer than two associated transmission routes were found.")
            decision = EvaluationDecision.PARTIAL
        elif intent == QueryIntent.SANAD_ANALYSIS and not any(
            h.transmission_route for h in usable_hadiths
        ):
            relevance_passed = True
            missing.append("No supported transmission chain was extracted.")
            decision = EvaluationDecision.PARTIAL
        elif contradictions:
            relevance_passed = True
            decision = EvaluationDecision.CONFLICTING
        else:
            relevance_passed = True
            decision = EvaluationDecision.SUFFICIENT

    unique_opinions = _count_unique_scholar_opinions(associated_gradings)
    result = EvaluationResult(
        decision=decision,
        relevance_passed=relevance_passed,
        text_match_type=best_match,
        highest_trust_level=highest_trust,
        attribution_verified=attribution_verified,
        reference_verified=reference_verified,
        contradictions=contradictions,
        missing_information=missing,
        rationale=(
            f"Decision={decision.value}, highest_trust={highest_trust.value}, "
            f"text_match={best_match.value}, unique_opinions={unique_opinions}, "
            f"contradictions={len(contradictions)}"
        ),
    )

    return {
        "evaluation_status": decision,
        "evaluation_result": result,
        "contradictions": contradictions,
        "missing_information": missing,
    }
