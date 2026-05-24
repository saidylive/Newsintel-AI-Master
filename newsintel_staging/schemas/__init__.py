"""Pydantic schemas for the staging pipeline."""

from .article import CanonicalArticle
from .base import EvidenceText, LocationMention, NumericValue, SourceSpan
from .incident import Incident, IncidentMember, IncidentNumberHistory
from .events import (
    PASS2_OUTPUT_MODELS,
    AccidentEvent,
    AccidentPass2Output,
    AccidentSubtype,
    CrimeEvent,
    CrimePass2Output,
    CrimeSubtype,
    CropReport,
    CropReportPass2Output,
    DisasterEvent,
    DisasterPass2Output,
    DisasterSubtype,
)
from .pass1 import Pass1Event, Pass1EventType, Pass1Output
from .promotion import (
    PromotionEntity,
    PromotionEvidence,
    PromotionMember,
    PromotionNumericValue,
    PromotionRecord,
)

__all__ = [
    "AccidentEvent",
    "AccidentPass2Output",
    "AccidentSubtype",
    "CanonicalArticle",
    "CrimeEvent",
    "CrimePass2Output",
    "CrimeSubtype",
    "CropReport",
    "CropReportPass2Output",
    "DisasterEvent",
    "DisasterPass2Output",
    "DisasterSubtype",
    "EvidenceText",
    "Incident",
    "IncidentMember",
    "IncidentNumberHistory",
    "LocationMention",
    "NumericValue",
    "PASS2_OUTPUT_MODELS",
    "Pass1Event",
    "Pass1EventType",
    "Pass1Output",
    "PromotionEntity",
    "PromotionEvidence",
    "PromotionMember",
    "PromotionNumericValue",
    "PromotionRecord",
    "SourceSpan",
]
