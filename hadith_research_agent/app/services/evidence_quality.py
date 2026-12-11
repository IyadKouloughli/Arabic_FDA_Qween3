"""Shared evidence eligibility rules used by evaluation and answer generation."""

from typing import Iterable

from app.schemas.evidence import (
    AttributionCategory,
    GradingEvidence,
    HadithAssociationStatus,
    HadithEvidence,
    NarratorEvidence,
    TextMatchType,
    TrustLevel,
)
from app.schemas.queries import QueryIntent
from app.services.arabic_normalization import normalize_arabic

_TRUSTED = {TrustLevel.TIER_1, TrustLevel.TIER_2, TrustLevel.TIER_3}
_STRONG_MATCHES = {
    TextMatchType.EXACT,
    TextMatchType.NORMALIZED_EXACT,
    TextMatchType.HIGH_CONFIDENCE,
}


def hadith_is_usable(evidence: HadithEvidence) -> bool:
    """Return whether a Hadith record has usable passage-level support."""
    if evidence.trust_level not in _TRUSTED:
        return False
    if evidence.text_match_type in (
        TextMatchType.NO_MATCH,
        TextMatchType.WEAK,
        TextMatchType.UNCERTAIN,
    ):
        return False
    if evidence.extraction_method == "whole_page_fallback":
        return False
    if evidence.provenance_verified:
        return evidence.hadith_association_status in (
            HadithAssociationStatus.VERIFIED_MATCH,
            HadithAssociationStatus.PROBABLE_MATCH,
        )
    return (
        evidence.extraction_method == "structured_record"
        and evidence.text_match_type in _STRONG_MATCHES
        and bool(evidence.hadith_text.strip())
    )


def grading_is_usable(evidence: GradingEvidence) -> bool:
    return (
        evidence.trust_level in _TRUSTED
        and evidence.hadith_association_status
        in (
            HadithAssociationStatus.VERIFIED_MATCH,
            HadithAssociationStatus.PROBABLE_MATCH,
        )
        and bool(evidence.grade_original.strip())
        and evidence.attribution_category == AttributionCategory.NAMED_SCHOLAR
        and bool(evidence.grading_authority)
        and bool(evidence.grading_excerpt or evidence.source_url)
    )


def narrator_evaluation_is_usable(evidence, evaluation) -> bool:
    """Require identity, attribution, and passage support for one reliability judgment."""
    import hashlib
    source_att = getattr(evidence, "_narrator_attestation", None)
    eval_att = getattr(evaluation, "_evaluation_attestation", None)
    if source_att is None or eval_att is None:
        return False
    if source_att.source_url != evidence.source_url or eval_att.source_url != evidence.source_url:
        return False
    if hashlib.sha256(source_att.document_content.encode("utf-8")).hexdigest() != source_att.document_hash:
        return False
    if hashlib.sha256(eval_att.document_content.encode("utf-8")).hexdigest() != eval_att.document_hash:
        return False
    if source_att.document_hash != eval_att.document_hash:
        return False
    if (
        source_att.passage_start < 0
        or source_att.passage_end > len(source_att.document_content)
        or eval_att.passage_start < 0
        or eval_att.passage_end > len(eval_att.document_content)
    ):
        return False
    if source_att.document_content[source_att.passage_start:source_att.passage_end] != source_att.exact_passage:
        return False
    if eval_att.document_content[eval_att.passage_start:eval_att.passage_end] != eval_att.exact_passage:
        return False
    if eval_att.requested_narrator != evidence.narrator_name_original:
        return False
    if normalize_arabic(eval_att.actual_subject) != normalize_arabic(evidence.narrator_name_original):
        return False
    if eval_att.actual_subject != source_att.entry_identity:
        return False
    provenance_bound = bool(eval_att.subject_rule and eval_att.scholar_or_book)
    return (
        evidence.identity_verified
        and not evidence.ambiguous_identity
        and evidence.trust_level in _TRUSTED
        and evidence.identity_basis in (
            "stable_source_entry_id",
            "verified_entry_heading",
        )
        and provenance_bound
        and bool(evidence.evidence_excerpt.strip())
        and bool(evaluation.evaluation_original.strip())
        and bool(evaluation.scholar_name.strip())
        and bool(evaluation.book_title.strip())
        and evaluation.identity_verified
        and evaluation.attribution_verified
        and evaluation.source_passage_verified
    )


def narrator_is_usable(
    evidence: NarratorEvidence,
    intent: QueryIntent = QueryIntent.NARRATOR_LOOKUP,
) -> bool:
    """Apply identity-aware eligibility shared by extraction consumers and rendering."""
    import hashlib
    source_att = getattr(evidence, "_narrator_attestation", None)
    if source_att is None:
        return False
    if hashlib.sha256(source_att.document_content.encode("utf-8")).hexdigest() != source_att.document_hash:
        return False
    if source_att.source_url != evidence.source_url:
        return False
    if source_att.entry_identity != evidence.narrator_name_original:
        return False
    if (
        source_att.passage_start < 0
        or source_att.passage_end > len(source_att.document_content)
    ):
        return False
    if source_att.document_content[source_att.passage_start:source_att.passage_end] != source_att.exact_passage:
        return False
    if evidence.evidence_excerpt != source_att.exact_passage:
        return False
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
    if not evidence.narrator_name_original.strip():
        return False
    if not evidence.evidence_excerpt.strip():
        return False
    if not evidence.source_url.strip() and not evidence.biographical_source.strip():
        return False

    if intent == QueryIntent.NARRATOR_RELIABILITY:
        return any(
            narrator_evaluation_is_usable(evidence, evaluation)
            for evaluation in evidence.scholarly_evaluations
        )

    return evidence.biography_verified and source_att.biography_attested


def strongest_match(evidence: Iterable[HadithEvidence]) -> TextMatchType:
    order = [
        TextMatchType.NO_MATCH,
        TextMatchType.UNCERTAIN,
        TextMatchType.WEAK,
        TextMatchType.SIMILAR,
        TextMatchType.PARTIAL,
        TextMatchType.HIGH_CONFIDENCE,
        TextMatchType.NORMALIZED_EXACT,
        TextMatchType.EXACT,
    ]
    best = TextMatchType.NO_MATCH
    for item in evidence:
        if order.index(item.text_match_type) > order.index(best):
            best = item.text_match_type
    return best
