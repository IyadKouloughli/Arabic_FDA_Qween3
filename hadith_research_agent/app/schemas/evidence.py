"""Pydantic schemas for search results, extracted evidence, and evaluation."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, PrivateAttr
from dataclasses import dataclass, field
from typing import Dict


class TrustLevel(str, Enum):
    TIER_1 = "TIER_1"
    TIER_2 = "TIER_2"
    TIER_3 = "TIER_3"
    UNVERIFIED = "UNVERIFIED"


class SourceCategory(str, Enum):
    PRIMARY_ENCYCLOPEDIA = "PRIMARY_ENCYCLOPEDIA"
    CANONICAL_COLLECTION_INDEX = "CANONICAL_COLLECTION_INDEX"
    CLASSICAL_LIBRARY = "CLASSICAL_LIBRARY"
    SCHOLARLY_INSTITUTION = "SCHOLARLY_INSTITUTION"
    SECONDARY_ARTICLE = "SECONDARY_ARTICLE"
    UNVERIFIED_WEB = "UNVERIFIED_WEB"


class TextMatchType(str, Enum):
    EXACT = "EXACT"
    NORMALIZED_EXACT = "NORMALIZED_EXACT"
    HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
    PARTIAL = "PARTIAL"
    WEAK = "WEAK"
    SIMILAR = "SIMILAR"
    UNCERTAIN = "UNCERTAIN"
    NO_MATCH = "NO_MATCH"


class AttributionCategory(str, Enum):
    NAMED_SCHOLAR = "NAMED_SCHOLAR"
    SCHOLAR_UNKNOWN = "SCHOLAR_UNKNOWN"
    PUBLISHER_ATTRIBUTION = "PUBLISHER_ATTRIBUTION"
    PLATFORM_ATTRIBUTION = "PLATFORM_ATTRIBUTION"
    UNATTRIBUTED = "UNATTRIBUTED"
    UNKNOWN = "UNKNOWN"


class HadithAssociationStatus(str, Enum):
    VERIFIED_MATCH = "VERIFIED_MATCH"
    PROBABLE_MATCH = "PROBABLE_MATCH"
    PARTIAL_MATCH = "PARTIAL_MATCH"
    UNVERIFIED = "UNVERIFIED"
    MISMATCH = "MISMATCH"


class GradingScope(str, Enum):
    HADITH_TEXT = "HADITH_TEXT"
    HADITH_CHAIN = "HADITH_CHAIN"
    COLLECTION_LEVEL = "COLLECTION_LEVEL"
    UNKNOWN = "UNKNOWN"


class EvaluationDecision(str, Enum):
    SUFFICIENT = "SUFFICIENT"
    PARTIAL = "PARTIAL"
    INSUFFICIENT = "INSUFFICIENT"
    CONFLICTING = "CONFLICTING"
    INVALID = "INVALID"


class SourceRegistryEntry(BaseModel):
    """Metadata describing a configured research source."""

    name: str
    domain: str
    source_category: SourceCategory
    trust_level: TrustLevel
    supported_query_types: List[str] = Field(default_factory=list)
    access_method: str
    api_availability: str
    usage_restrictions: List[str] = Field(default_factory=list)
    provides_original_judgments: bool = False
    suitable_for_narrator_research: bool = False
    suitable_for_grading_research: bool = False


class RawSearchResult(BaseModel):
    """Standardized search result returned by any research provider."""

    provider: str
    original_query: str
    title: str = ""
    url: str = ""
    domain: str = ""
    snippet: str = ""
    retrieval_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    retrieved_content: Optional[str] = None
    http_status: Optional[int] = None
    source_classification: Optional[SourceRegistryEntry] = None
    structured_payload: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class HadithEvidence(BaseModel):
    """Structured Hadith text and reference evidence."""

    hadith_text: str
    text_match_type: TextMatchType = TextMatchType.UNCERTAIN
    narrator: Optional[str] = None
    collection: Optional[str] = None
    book: Optional[str] = None
    chapter: Optional[str] = None
    hadith_reference: Optional[str] = None
    source_name: str
    source_url: str
    original_language: str = "ar"
    evidence_excerpt: str = ""
    retrieval_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    trust_level: TrustLevel = TrustLevel.UNVERIFIED
    source_domain: Optional[str] = None
    passage_start: Optional[int] = None
    passage_end: Optional[int] = None
    passage_section: Optional[str] = None
    extraction_method: str = "structured_record"
    provenance_verified: bool = False
    field_provenance: Dict[str, str] = Field(default_factory=dict)
    hadith_association_status: HadithAssociationStatus = HadithAssociationStatus.UNVERIFIED
    resolved_hadith_key: Optional[str] = None
    transmission_route: Optional[str] = None


class GradingEvidence(BaseModel):
    """Structured Hadith grading evidence with strict attribution and Hadith identity association."""

    hadith_identifier: str = ""
    hadith_text: str = ""
    grade_original: str
    grading_scholar: str = "غير منسوب / غير محدد"
    grading_authority: Optional[str] = None
    publisher_or_platform: Optional[str] = None
    attribution_category: AttributionCategory = AttributionCategory.UNKNOWN
    hadith_association_status: HadithAssociationStatus = HadithAssociationStatus.UNVERIFIED
    resolved_hadith_key: Optional[str] = None
    grading_source: str
    source_reference: Optional[str] = None
    source_url: str
    grading_scope: GradingScope = GradingScope.UNKNOWN
    grading_excerpt: str = ""
    trust_level: TrustLevel = TrustLevel.UNVERIFIED


@dataclass(frozen=True)
class NarratorEvaluationAttestation:
    document_hash: str
    document_content: str
    source_url: str
    passage_start: int
    passage_end: int
    exact_passage: str
    requested_narrator: str
    actual_subject: str
    scholar_or_book: str
    subject_rule: str


@dataclass(frozen=True)
class NarratorSourceAttestation:
    document_hash: str
    document_content: str
    source_url: str
    passage_start: int
    passage_end: int
    exact_passage: str
    entry_identity: str
    identity_basis: str
    identity_subject_rule: str
    biography_attested: bool
    biography_passage_start: Optional[int]
    biography_passage_end: Optional[int]
    biography_subject_rule: str
    evaluation_attestations: List["NarratorEvaluationAttestation"] = field(default_factory=list)


class ScholarlyNarratorEvaluation(BaseModel):
    """A single scholar's reliability evaluation of a narrator."""

    scholar_name: str
    evaluation_original: str
    original_quotation: str = ""
    book_title: str
    author: Optional[str] = None
    volume: Optional[str] = None
    page: Optional[str] = None
    source_url: Optional[str] = None
    extraction_confidence: float = 0.0
    identity_confidence: float = 0.0
    identity_verified: bool = False
    attribution_verified: bool = False
    source_passage_verified: bool = False
    evaluation_provenance: Dict[str, str] = Field(default_factory=dict)
    _evaluation_attestation: Optional[NarratorEvaluationAttestation] = PrivateAttr(default=None)


class NarratorEvidence(BaseModel):
    """Structured narrator biography and reliability evidence."""

    narrator_name_original: str
    normalized_name: str
    kunyah: Optional[str] = None
    lineage: Optional[str] = None
    nasab: Optional[str] = None
    nisbah: Optional[str] = None
    narrator_identifiers: List[str] = Field(default_factory=list)
    birth_or_death_dates_if_available: Optional[str] = None
    teachers: List[str] = Field(default_factory=list)
    students: List[str] = Field(default_factory=list)
    scholarly_evaluations: List[ScholarlyNarratorEvaluation] = Field(default_factory=list)
    biographical_source: str = ""
    source_url: str = ""
    evidence_excerpt: str = ""
    identity_confidence: float = 0.0
    ambiguous_identity: bool = False
    identity_verified: bool = False
    identity_basis: str = ""
    identity_provenance: Dict[str, str] = Field(default_factory=dict)
    biography_verified: bool = False
    trust_level: TrustLevel = TrustLevel.UNVERIFIED
    _narrator_attestation: Optional[NarratorSourceAttestation] = PrivateAttr(default=None)


class ContradictionRecord(BaseModel):
    """Represents a detected contradiction or scholarly disagreement."""

    topic: str
    description: str
    positions: List[str] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    """Structured output from the evidence_evaluator node."""

    decision: EvaluationDecision
    relevance_passed: bool = False
    text_match_type: TextMatchType = TextMatchType.UNCERTAIN
    highest_trust_level: TrustLevel = TrustLevel.UNVERIFIED
    attribution_verified: bool = False
    reference_verified: bool = False
    contradictions: List[ContradictionRecord] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    rationale: str = ""

