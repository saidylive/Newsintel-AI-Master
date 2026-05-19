"""Neural-network classifier wrappers for Bangla news."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import (
    EVENT_DETECTION_LABELS,
    EVENT_TYPES,
    NEWS_CATEGORIES,
    NUMERIC_RELEVANCE_LABELS,
    NNClassificationResult,
)


class TransformerClassifier:
    """Hugging Face sequence classifier loaded from a local model path."""

    def __init__(self, model_path: str | Path, labels: list[str], max_length: int = 512) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Classifier model path does not exist: {self.model_path}")
        if not labels:
            raise ValueError("labels must not be empty")
        self.labels = labels
        self.max_length = max_length

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install torch and transformers to use TransformerClassifier") from exc

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_path))
        self.model.to(self.device)
        self.model.eval()

        mapping_file = self.model_path / "label_mapping.json"
        if mapping_file.exists():
            data = json.loads(mapping_file.read_text(encoding="utf-8"))
            self.labels = [data["id2label"][str(i)] for i in range(len(data["id2label"]))]

    def predict(self, text: str) -> NNClassificationResult:
        with self.torch.no_grad():
            encoded = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**encoded).logits[0]
            probs_tensor = self.torch.softmax(logits, dim=-1).detach().cpu()
        probabilities = {
            self.labels[i]: float(probs_tensor[i])
            for i in range(min(len(self.labels), len(probs_tensor)))
        }
        label = max(probabilities, key=probabilities.get)
        return NNClassificationResult(label=label, confidence=probabilities[label], probabilities=probabilities)


class _HeuristicClassifier:
    def __init__(self, labels: list[str], task: str) -> None:
        self.labels = labels
        self.task = task

    def predict(self, text: str) -> NNClassificationResult:
        normalized = text.lower()
        label = self._label(normalized)
        confidence = 0.8 if label not in {"other", "no_event", "not_numeric_event"} else 0.7
        probabilities = {item: 0.0 for item in self.labels}
        probabilities[label] = confidence
        remainder = max(0.0, 1.0 - confidence)
        others = [item for item in self.labels if item != label]
        for item in others:
            probabilities[item] = remainder / max(len(others), 1)
        return NNClassificationResult(label=label, confidence=confidence, probabilities=probabilities)

    def _label(self, text: str) -> str:
        if self.task == "category":
            if any(word in text for word in ["দুর্ঘটনা", "সংঘর্ষ", "চাপা", "accident"]):
                return "accident"
            if any(word in text for word in ["হত্যা", "খুন", "গ্রেপ্তার", "আটক", "crime"]):
                return "crime"
            if any(word in text for word in ["আগুন", "অগ্নিকাণ্ড", "দগ্ধ", "fire"]):
                return "fire_disaster"
            return "other"
        if self.task == "numeric":
            return "numeric_event" if any(ch.isdigit() for ch in text) else "not_numeric_event"
        if self.task == "event":
            triggers = ["নিহত", "আহত", "গ্রেপ্তার", "আটক", "আগুন", "দুর্ঘটনা", "সংঘর্ষ", "মামলা"]
            return "has_event" if any(trigger in text for trigger in triggers) else "no_event"
        if self.task == "event_type":
            if any(word in text for word in ["দুর্ঘটনা", "সংঘর্ষ", "চাপা"]):
                return "road_accident"
            if any(word in text for word in ["হত্যা", "খুন"]):
                return "murder"
            if any(word in text for word in ["গ্রেপ্তার", "আটক", "মামলা"]):
                return "crime_arrest"
            if any(word in text for word in ["আগুন", "অগ্নিকাণ্ড", "দগ্ধ"]):
                return "fire"
            return "other"
        return self.labels[-1]


class BanglaNNClassifier:
    """Container for all NN classifiers used by the pre-extraction pipeline.

    Pass explicit classifier instances in tests, or local model paths in production.
    When neither is supplied, conservative heuristic classifiers are used so the
    preprocessing package remains usable before model training is complete.
    """

    def __init__(
        self,
        category_model_path: str | Path | None = None,
        numeric_relevance_model_path: str | Path | None = None,
        event_detection_model_path: str | Path | None = None,
        event_type_model_path: str | Path | None = None,
        category_classifier: Any | None = None,
        numeric_relevance_classifier: Any | None = None,
        event_detection_classifier: Any | None = None,
        event_type_classifier: Any | None = None,
    ) -> None:
        self.category_classifier = category_classifier or self._build(
            category_model_path, NEWS_CATEGORIES, "category"
        )
        self.numeric_relevance_classifier = numeric_relevance_classifier or self._build(
            numeric_relevance_model_path, NUMERIC_RELEVANCE_LABELS, "numeric"
        )
        self.event_detection_classifier = event_detection_classifier or self._build(
            event_detection_model_path, EVENT_DETECTION_LABELS, "event"
        )
        self.event_type_classifier = event_type_classifier or self._build(
            event_type_model_path, EVENT_TYPES, "event_type"
        )

    @staticmethod
    def _build(model_path: str | Path | None, labels: list[str], task: str) -> Any:
        return TransformerClassifier(model_path, labels) if model_path else _HeuristicClassifier(labels, task)

    @staticmethod
    def build_text(article: Any) -> str:
        if isinstance(article, dict):
            title = article.get("title") or article.get("title_clean") or ""
            section = article.get("section") or ""
            tags = article.get("tags") or []
            body = article.get("body") or article.get("body_clean") or ""
        else:
            title = getattr(article, "title", "") or ""
            section = getattr(article, "section", "") or ""
            tags = getattr(article, "tags", []) or []
            body = getattr(article, "body", "") or ""
        tag_text = ", ".join(tags) if isinstance(tags, list) else str(tags)
        return f"{title}\n{section}\n{tag_text}\n{body}".strip()

    def classify_category(self, article: Any) -> NNClassificationResult:
        return self.category_classifier.predict(self.build_text(article))

    def classify_numeric_relevance(self, article: Any) -> NNClassificationResult:
        return self.numeric_relevance_classifier.predict(self.build_text(article))

    def detect_event(self, article: Any) -> NNClassificationResult:
        return self.event_detection_classifier.predict(self.build_text(article))

    def classify_event_type(self, article: Any) -> NNClassificationResult:
        return self.event_type_classifier.predict(self.build_text(article))
