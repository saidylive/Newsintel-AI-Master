"""Event candidate detection for Bangla news articles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .classifiers import BanglaNNClassifier
from .schemas import EventCandidateResult, NNClassificationResult


TRIGGER_WORDS = [
    "নিহত",
    "আহত",
    "মৃত",
    "গ্রেপ্তার",
    "আটক",
    "মামলা",
    "আগুন",
    "অগ্নিকাণ্ড",
    "ক্ষতি",
    "উৎপাদন",
    "দাম",
    "মূল্য",
    "বৃদ্ধি",
    "কমেছে",
    "বেড়েছে",
    "বেড়েছে",
    "অনুমোদন",
    "স্থগিত",
    "নির্দেশ",
    "ভর্তি",
    "চালু",
    "বন্ধ",
    "বরাদ্দ",
    "আক্রান্ত",
    "রোগী",
    "ফসল",
    "বন্যা",
    "দুর্ঘটনা",
    "সংঘর্ষ",
]


@dataclass(slots=True)
class EventCandidateDetector:
    """Combine NN event detection with optional trigger-word evidence."""

    nn_classifier: BanglaNNClassifier
    threshold: float = 0.60
    use_triggers: bool = True

    def detect(self, article: Any) -> EventCandidateResult:
        text = self.nn_classifier.build_text(article)
        nn_result: NNClassificationResult = self.nn_classifier.detect_event(article)
        trigger_words = [word for word in TRIGGER_WORDS if word in text] if self.use_triggers else []
        has_nn_event = nn_result.label == "has_event" and nn_result.confidence >= self.threshold
        has_candidate = has_nn_event or bool(trigger_words)
        return EventCandidateResult(
            has_event_candidate=has_candidate,
            confidence=nn_result.confidence if has_nn_event else (0.60 if trigger_words else nn_result.confidence),
            trigger_words=trigger_words,
            rejection_reason=None if has_candidate else "NN event detector found no reliable event.",
        )
