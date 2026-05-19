"""Numeric-event relevance gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .classifiers import BanglaNNClassifier
from .numbers import BanglaNumberNormalizer
from .schemas import NumericMention, NumericRelevanceResult


EVENT_RELATED_TERMS = [
    "নিহত",
    "আহত",
    "মৃত",
    "গ্রেপ্তার",
    "আটক",
    "মামলা",
    "ক্ষতি",
    "দগ্ধ",
    "রোগী",
    "আক্রান্ত",
    "দুর্ঘটনা",
    "সংঘর্ষ",
    "আগুন",
    "অগ্নিকাণ্ড",
    "দাম",
    "মূল্য",
    "উৎপাদন",
    "বরাদ্দ",
]


@dataclass(slots=True)
class NumericRelevanceDetector:
    """Decide whether an article has explicit numeric event content."""

    nn_classifier: BanglaNNClassifier
    number_normalizer: BanglaNumberNormalizer
    threshold: float = 0.60

    def detect(self, article: Any) -> NumericRelevanceResult:
        text = self.nn_classifier.build_text(article)
        mentions = self.number_normalizer.extract_numeric_mentions(text)
        nn_numeric = self.nn_classifier.classify_numeric_relevance(article)
        nn_event = self.nn_classifier.detect_event(article)

        has_numeric = bool(mentions)
        has_numeric_event = nn_numeric.label == "numeric_event" and nn_numeric.confidence >= self.threshold
        has_event = nn_event.label == "has_event" and nn_event.confidence >= self.threshold
        event_related_mentions = self._event_related_mentions(mentions)

        rejection_reason: str | None = None
        if not has_numeric:
            rejection_reason = "No explicit numeric value found."
        elif not has_numeric_event:
            rejection_reason = "NN numeric relevance detector found no numeric event."
        elif not has_event:
            rejection_reason = "NN event detector found no reliable event."
        elif not event_related_mentions:
            rejection_reason = "Numeric values found, but none are event-related."

        should_run = rejection_reason is None
        return NumericRelevanceResult(
            label=nn_numeric.label,
            confidence=nn_numeric.confidence,
            has_numeric_value=has_numeric,
            extraction_should_run=should_run,
            rejection_reason=rejection_reason,
            numeric_mentions=event_related_mentions if should_run else mentions,
        )

    @staticmethod
    def _event_related_mentions(mentions: list[NumericMention]) -> list[NumericMention]:
        related = [
            mention
            for mention in mentions
            if (mention.unit in EVENT_RELATED_TERMS)
            or any(term in mention.context for term in EVENT_RELATED_TERMS)
        ]
        return related
