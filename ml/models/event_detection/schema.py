"""I/O contract for the Event Detector.

Registry key ``relevance``; Hugging Face ``saidylive/newsintel-relevance``.
See ml/common/registry.py for the artifact contract these types accompany.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ml.models.common import StageOutput

LABELS: tuple[str, str] = ("not_relevant", "relevant")


class RelevanceInput(BaseModel):
    """Single-text input. Title and lead carry the signal; the model truncates
    at 256 tokens, so passing the full body costs time without adding recall."""

    doc_id: str
    text: str = Field(description="Title + lead, or the article body")


class RelevanceOutput(StageOutput):
    """The gate decision.

    ``score`` is the probability of the ``relevant`` class. ``relevant`` is that
    score compared against the tuned threshold shipped in the bundle
    (``relevance_threshold.json``) — NOT a plain argmax. The threshold is chosen
    to hold recall at or above the configured floor, because a document dropped
    here is invisible to every downstream stage.
    """

    stage: str = "event_detection"
    score: float = Field(ge=0.0, le=1.0, description="P(relevant)")
    relevant: bool
    threshold: float = Field(ge=0.0, le=1.0, description="Threshold actually applied")
