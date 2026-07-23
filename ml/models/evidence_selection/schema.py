"""I/O contract for the Evidence Selector.

Registry key ``evidence``; Hugging Face ``saidylive/newsintel-evidence``.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ml.models.common import Span, StageOutput

LABELS: tuple[str, str] = ("not_evidence", "evidence")


class EvidenceInput(BaseModel):
    """A text *pair* model: it scores each sentence against a target condition.

    The same sentence scores differently under different targets — "at least
    three died" is strong evidence for a death count and weak evidence for a
    location. That conditioning is what makes the output usable as a citation
    in the UI rather than a generic summary.
    """

    doc_id: str
    target: str = Field(description="What we are seeking evidence for, e.g. 'death_count'")
    sentences: list[str] = Field(description="Candidate sentences, in document order")
    top_k: int = Field(default=3, ge=1, description="How many sentences to return")


class ScoredSentence(BaseModel):
    index: int = Field(ge=0, description="Position in the input sentence list")
    text: str
    score: float = Field(ge=0.0, le=1.0, description="P(evidence | target, sentence)")
    span: Span | None = Field(default=None, description="Offset into the source document")


class EvidenceOutput(StageOutput):
    stage: str = "evidence_selection"
    target: str
    selected: list[ScoredSentence] = Field(description="Top-k, highest score first")
