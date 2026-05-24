"""Promotion payload schema — the staging pipeline's final deliverable.

One :class:`PromotionRecord` per incident. Schema is FROZEN at design
time so a future backend importer can target it without surprises.

Mapping to the existing backend tables (per Q9 — promotion is unchanged,
this is the shape the importer will consume LATER):

- one PromotionRecord row → one ``extracted_event_staging`` row
  (``raw_output`` = the full PromotionRecord as JSON)
- one PromotionRecord → one ``news_events`` row (top-level flat fields)
- ``entities`` list  → many ``event_entities`` rows
- ``evidence`` list  → many ``event_evidence`` rows

The arrays are intentionally flat (no further nesting) so pyarrow stores
them efficiently and SQL-style filtering works.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PromotionMember(BaseModel):
    """One article-level event that contributed to an incident."""

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(..., min_length=1)
    event_index: int = Field(..., ge=0)
    source: str | None = None
    published_at: datetime | None = None
    summary: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PromotionEvidence(BaseModel):
    """One verbatim quote supporting the incident (from any member)."""

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(..., min_length=1)
    event_index: int = Field(..., ge=0)
    field: Literal["title", "body"]
    text: str = Field(..., min_length=1)


class PromotionEntity(BaseModel):
    """One extracted entity (vehicle, weapon, etc.) from any member."""

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(..., min_length=1)
    event_index: int = Field(..., ge=0)
    entity_type: str = Field(..., min_length=1, description='"vehicle" | "weapon" | …')
    entity_name: str = Field(..., min_length=1)


class PromotionNumericValue(BaseModel):
    """One numeric metric reported by one member."""

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(..., min_length=1)
    event_index: int = Field(..., ge=0)
    metric_name: str = Field(..., min_length=1)
    value: float
    unit: str | None = None
    published_at: datetime | None = None


class PromotionRecord(BaseModel):
    """One incident, fully unpacked into a backend-importer-friendly row."""

    model_config = ConfigDict(extra="forbid")

    # ---- Identity ------------------------------------------------------- #
    incident_id: str = Field(..., min_length=1)
    event_type: Literal["accident", "disaster", "crop_report", "crime"]
    subtype: str | None = None

    # ---- Time --------------------------------------------------------- #
    canonical_date: date | None = None
    earliest_published_at: datetime | None = None
    latest_published_at: datetime | None = None

    # ---- Location (flat — promoted from canonical_location.LocationMention) #
    country: str | None = None
    division: str | None = None
    district: str | None = None
    upazila: str | None = None
    location_text: str | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    geonames_id: int | None = None

    # ---- Summary + provenance ---------------------------------------- #
    summary: str = Field(..., min_length=1)
    member_count: int = Field(..., ge=1)
    top_confidence: float = Field(..., ge=0.0, le=1.0)
    source_publishers: list[str] = Field(default_factory=list)
    extraction_model: str | None = None

    # ---- Nested arrays ---------------------------------------------- #
    members: list[PromotionMember] = Field(..., min_length=1)
    evidence: list[PromotionEvidence] = Field(default_factory=list)
    entities: list[PromotionEntity] = Field(default_factory=list)
    numeric_values: list[PromotionNumericValue] = Field(default_factory=list)
