"""Incident schemas — output of notebook 11 (clustering).

An :class:`Incident` is one real-world event (a specific bus crash, a
specific flood, a specific robbery). Multiple article-level
:class:`~newsintel_staging.schemas.events` records — possibly from many
publishers reporting the same incident — collapse into one Incident with
a list of :class:`IncidentMember` references.

:class:`IncidentNumberHistory` is the long-form sibling parquet: one row
per ``(incident_id, member_article_id, metric_name)`` triple. Useful
for studying how a reported death toll evolved across multiple updates.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .base import LocationMention


class IncidentMember(BaseModel):
    """One article-level event row that contributed to an incident cluster."""

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(..., min_length=1)
    event_index: int = Field(..., ge=0)
    event_type: str = Field(..., min_length=1)
    published_at: datetime | None = None
    summary: str = Field(..., min_length=1)
    location_text: str | None = None
    event_date_text: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)


class Incident(BaseModel):
    """One real-world incident cluster, written to ``s11_incidents_<type>.parquet``."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(..., min_length=1, description="Stable, deterministic id.")
    event_type: Literal["accident", "disaster", "crop_report", "crime"]
    subtype: str | None = Field(
        default=None,
        description="Per-type subtype (accident_subtype, disaster_subtype, crime_subtype, or crop_name).",
    )
    canonical_location: LocationMention | None = Field(
        default=None,
        description="Best-fit location for the incident (taken from the highest-confidence resolved member).",
    )
    canonical_date: date | None = Field(
        default=None,
        description="Best-fit incident date (earliest member's published_at, as a date).",
    )
    earliest_published_at: datetime | None = None
    latest_published_at: datetime | None = None
    member_count: int = Field(..., ge=1)
    summary: str = Field(..., min_length=1, description="Longest member summary.")
    members: list[IncidentMember] = Field(..., min_length=1)


class IncidentNumberHistory(BaseModel):
    """One numeric data point inside an incident.

    Rows in ``s11_incidents_number_history.parquet`` — one per
    ``(incident_id, article_id, metric_name)`` triple where the member
    event had a populated numeric field.
    """

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(..., min_length=1)
    event_type: Literal["accident", "disaster", "crop_report", "crime"]
    article_id: str = Field(..., min_length=1)
    event_index: int = Field(..., ge=0)
    metric_name: str = Field(..., min_length=1, description="e.g., 'death_count', 'area_hectares'.")
    value: float
    unit: str | None = None
    published_at: datetime | None = Field(
        default=None,
        description="When the article reporting this value was published — orders the history.",
    )
