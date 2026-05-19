"""Same-event detection with multilingual sentence embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(slots=True)
class SameEventDetector:
    """Compare whether two articles/events describe the same incident."""

    model_name: str = DEFAULT_EMBEDDING_MODEL
    threshold: float = 0.85
    model: Any | None = None

    def __post_init__(self) -> None:
        if self.model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers to use SameEventDetector") from exc
        self.model = SentenceTransformer(self.model_name)

    def embed(self, text: str) -> np.ndarray:
        return np.asarray(self.model.encode([text], normalize_embeddings=True)[0], dtype=np.float32)

    def similarity(self, left_text: str, right_text: str) -> float:
        left = self.embed(left_text)
        right = self.embed(right_text)
        return float(np.dot(left, right))

    def is_same_event(self, left_text: str, right_text: str) -> tuple[bool, float]:
        score = self.similarity(left_text, right_text)
        return score >= self.threshold, score
