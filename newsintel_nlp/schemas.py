"""Shared schemas and labels for Bangla news pre-extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


NEWS_CATEGORIES = [
    "accident",
    "crime",
    "fire_disaster",
    "disaster",
    "health",
    "agriculture",
    "education",
    "economy",
    "technology",
    "government",
    "politics",
    "business",
    "sports",
    "other",
]

NUMERIC_RELEVANCE_LABELS = ["not_numeric_event", "numeric_event"]
EVENT_DETECTION_LABELS = ["no_event", "has_event"]

EVENT_TYPES = [
    "road_accident",
    "murder",
    "fire",
    "flood",
    "price_increase",
    "crop_production",
    "disease_outbreak",
    "education_action",
    "government_order",
    "crime_arrest",
    "other",
]


@dataclass(slots=True)
class CleanedArticle:
    """Cleaned article fields while preserving raw body text."""

    id: str | None
    external_id: str | None
    url: str | None
    title: str
    section: str
    tags: list[str]
    published_at: Any | None
    published_iso: str | None
    body: str
    original_body: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class NumericMention:
    """A numeric value found in text with its unit and local context."""

    original_text: str
    normalized_value: float
    unit: str | None
    context: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        value = data["normalized_value"]
        if isinstance(value, float) and value.is_integer():
            data["normalized_value"] = int(value)
        return data


@dataclass(slots=True)
class NNClassificationResult:
    """Classifier prediction result."""

    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class NumericRelevanceResult:
    """Decision for whether an article should proceed to LLM extraction."""

    label: str
    confidence: float
    has_numeric_value: bool
    extraction_should_run: bool
    rejection_reason: str | None
    numeric_mentions: list[NumericMention] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["numeric_mentions"] = [mention.to_dict() for mention in self.numeric_mentions]
        return data


@dataclass(slots=True)
class EventCandidateResult:
    """Event candidate detection result."""

    has_event_candidate: bool
    confidence: float
    trigger_words: list[str] = field(default_factory=list)
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PipelineResult:
    """End-to-end pre-extraction output."""

    article_id: str | None
    published_at: Any | None
    title_clean: str
    body_clean: str
    classification: NNClassificationResult
    event_detection: NNClassificationResult
    numeric_relevance: NumericRelevanceResult
    event_type: NNClassificationResult | None
    ollama_payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "published_at": self.published_at,
            "title_clean": self.title_clean,
            "body_clean": self.body_clean,
            "classification": {
                "primary_category": self.classification.label,
                "confidence": self.classification.confidence,
                "probabilities": self.classification.probabilities,
            },
            "event_detection": {
                "label": self.event_detection.label,
                "confidence": self.event_detection.confidence,
                "probabilities": self.event_detection.probabilities,
            },
            "numeric_relevance": self.numeric_relevance.to_dict(),
            "event_type": None
            if self.event_type is None
            else {
                "label": self.event_type.label,
                "confidence": self.event_type.confidence,
                "probabilities": self.event_type.probabilities,
            },
            "ollama_payload": self.ollama_payload,
        }
