"""Main Bangla news pre-extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cleaning import BanglaTextCleaner
from .classifiers import BanglaNNClassifier
from .numbers import BanglaNumberNormalizer
from .numeric_relevance import NumericRelevanceDetector
from .schemas import PipelineResult


@dataclass(slots=True)
class BanglaNewsPreExtractionPipeline:
    """Prepare Bangla news articles for numeric-event LLM extraction."""

    cleaner: BanglaTextCleaner | None = None
    number_normalizer: BanglaNumberNormalizer | None = None
    nn_classifier: BanglaNNClassifier | None = None
    threshold: float = 0.60
    numeric_detector: NumericRelevanceDetector = field(init=False)

    def __post_init__(self) -> None:
        self.cleaner = self.cleaner or BanglaTextCleaner()
        self.number_normalizer = self.number_normalizer or BanglaNumberNormalizer()
        self.nn_classifier = self.nn_classifier or BanglaNNClassifier()
        self.numeric_detector = NumericRelevanceDetector(
            nn_classifier=self.nn_classifier,
            number_normalizer=self.number_normalizer,
            threshold=self.threshold,
        )

    def run(self, article: dict[str, Any]) -> PipelineResult:
        cleaned = self.cleaner.clean_article(article)
        cleaned.body = self.number_normalizer.normalize_number_expressions(cleaned.body)
        cleaned.title = self.number_normalizer.normalize_number_expressions(cleaned.title)

        classification = self.nn_classifier.classify_category(cleaned)
        event_detection = self.nn_classifier.detect_event(cleaned)
        numeric_relevance = self.numeric_detector.detect(cleaned)
        event_type = (
            self.nn_classifier.classify_event_type(cleaned)
            if numeric_relevance.extraction_should_run
            else None
        )
        event_type_hint = event_type.label if event_type else None

        ollama_payload = {
            "should_send": numeric_relevance.extraction_should_run,
            "article_id": cleaned.id,
            "title": cleaned.title,
            "body": cleaned.body,
            "category": classification.label,
            "event_type_hint": event_type_hint,
            "numeric_mentions": [mention.to_dict() for mention in numeric_relevance.numeric_mentions],
        }
        if not numeric_relevance.extraction_should_run:
            ollama_payload["rejection_reason"] = numeric_relevance.rejection_reason

        return PipelineResult(
            article_id=cleaned.id,
            published_at=cleaned.published_at,
            title_clean=cleaned.title,
            body_clean=cleaned.body,
            classification=classification,
            event_detection=event_detection,
            numeric_relevance=numeric_relevance,
            event_type=event_type,
            ollama_payload=ollama_payload,
        )
