"""Types shared across the five model schemas.

Kept deliberately small. Anything a single model needs belongs in that model's
``schema.py``; anything the pipeline needs to pass *between* models belongs
here, so the stage boundaries stay explicit.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A news document entering the pipeline."""

    doc_id: str = Field(description="Stable identifier for the source article")
    text: str = Field(description="Article body; may be Bengali, English, or mixed")
    title: str | None = Field(default=None, description="Headline, when available")
    language: str | None = Field(default=None, description="ISO 639-1 code, e.g. 'bn' or 'en'")
    published_at: str | None = Field(default=None, description="ISO 8601 timestamp")
    source: str | None = Field(default=None, description="Publisher name or domain")


class Span(BaseModel):
    """A character span in the document, with the surface form it covers."""

    start: int = Field(ge=0, description="Inclusive character offset into the source text")
    end: int = Field(gt=0, description="Exclusive character offset into the source text")
    text: str = Field(description="Surface form at [start, end)")


class ScoredLabel(BaseModel):
    """One label with the probability the model assigned it."""

    label: str
    score: float = Field(ge=0.0, le=1.0)


class StageOutput(BaseModel):
    """Fields every stage reports, so a pipeline run is auditable end to end."""

    doc_id: str
    model_version: str = Field(description="Bundle version from model_manifest.json")
    stage: str = Field(description="Pipeline stage name, e.g. 'event_detection'")
