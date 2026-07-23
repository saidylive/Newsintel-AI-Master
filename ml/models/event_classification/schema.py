"""I/O contract for the Event Classifier.

Registry key ``event_type``; Hugging Face ``saidylive/newsintel-event-type``.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ml.models.common import StageOutput

LABELS: tuple[str, ...] = ("accident", "disaster", "crime")


class EventTypeInput(BaseModel):
    doc_id: str
    text: str = Field(description="Title + lead, or the article body")


class EventTypeOutput(StageOutput):
    """Multi-label, not multi-class.

    A single report can be an accident *and* a disaster (a bus swept off a road
    during a flood), so the head is sigmoid and each label has its own tuned
    threshold from ``event_type_thresholds.json``. ``fired`` may be empty even
    for a document the gate accepted — that is a legitimate outcome, not a bug.
    """

    stage: str = "event_classification"
    scores: dict[str, float] = Field(description="label -> sigmoid probability")
    fired: list[str] = Field(default_factory=list,
                             description="Labels whose score cleared their own threshold")
    thresholds: dict[str, float] = Field(default_factory=dict)
