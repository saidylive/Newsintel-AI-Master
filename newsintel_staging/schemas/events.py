"""Pass-2 event schemas — one per target type.

For each article a Pass-1 classification flagged, Pass-2 calls the LLM
with the article body and the per-type JSON schema and parses the
response into one of the four event models below.

Each event model carries:
- ``article_id`` so we can join back to the canonical article
- ``event_type`` (Literal) so a downstream union can discriminate
- numeric fields that are ALWAYS ``int | None`` / ``float | None`` —
  Pass-2 sets them only when the article states an explicit number
- a free-text ``location_text`` and ``event_date_text`` (resolved later
  in notebooks 09 and 10)
- a non-empty ``evidence_spans`` list — :class:`EvidenceText`, one per
  fact the model relied on
- a self-reported ``confidence`` ∈ [0, 1]

The ``Pass2Output_*`` wrappers contain ``events: list[EventModel]``
so one article can yield multiple incidents of the same type.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .base import EvidenceText


# --------------------------------------------------------------------------- #
# Subtype enums
# --------------------------------------------------------------------------- #


class AccidentSubtype(StrEnum):
    road = "road"
    rail = "rail"
    industrial = "industrial"
    marine = "marine"
    air = "air"
    other = "other"


class DisasterSubtype(StrEnum):
    flood = "flood"
    cyclone = "cyclone"
    earthquake = "earthquake"
    fire = "fire"
    landslide = "landslide"
    storm = "storm"
    tsunami = "tsunami"
    drought = "drought"
    other = "other"


class CrimeSubtype(StrEnum):
    murder = "murder"
    rape = "rape"
    robbery = "robbery"
    assault = "assault"
    kidnapping = "kidnapping"
    arrest = "arrest"
    drug_bust = "drug_bust"
    theft = "theft"
    other = "other"


# --------------------------------------------------------------------------- #
# Per-type event models
# --------------------------------------------------------------------------- #


class AccidentEvent(BaseModel):
    """One specific accident incident extracted from an article."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    article_id: str = Field(..., min_length=1)
    event_type: Literal["accident"] = Field(default="accident", frozen=True)
    accident_subtype: AccidentSubtype = Field(
        ...,
        description="Best-fit accident category.",
    )
    death_count: int | None = Field(default=None, ge=0)
    injury_count: int | None = Field(default=None, ge=0)
    missing_count: int | None = Field(default=None, ge=0)
    vehicles_involved: list[str] = Field(
        default_factory=list,
        description='Vehicle types explicitly mentioned (e.g., ["bus", "truck"]).',
    )
    location_text: str | None = Field(
        default=None,
        description="Verbatim location string. Resolved to lat/lon by notebook 09.",
    )
    event_date_text: str | None = Field(
        default=None,
        description="Verbatim date/time reference. Resolved by notebook 10.",
    )
    summary: str = Field(..., min_length=1)
    evidence_spans: list[EvidenceText] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


class DisasterEvent(BaseModel):
    """One specific disaster incident."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    article_id: str = Field(..., min_length=1)
    event_type: Literal["disaster"] = Field(default="disaster", frozen=True)
    disaster_subtype: DisasterSubtype
    affected_count: int | None = Field(default=None, ge=0)
    death_count: int | None = Field(default=None, ge=0)
    injury_count: int | None = Field(default=None, ge=0)
    displaced_count: int | None = Field(default=None, ge=0)
    damage_amount_text: str | None = Field(
        default=None,
        description='Verbatim damage amount (e.g., "Tk 50 crore"). Notebook 10 normalizes.',
    )
    damage_currency: str | None = Field(
        default=None,
        description='Currency code or symbol (e.g., "BDT", "USD") if explicitly stated.',
    )
    location_text: str | None = None
    event_date_text: str | None = None
    summary: str = Field(..., min_length=1)
    evidence_spans: list[EvidenceText] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


class CropReport(BaseModel):
    """One agricultural production report.

    Unlike accident/disaster/crime, a crop_report isn't an "incident" —
    it's a data point about expected/actual output for a crop in a
    location and season.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    article_id: str = Field(..., min_length=1)
    event_type: Literal["crop_report"] = Field(default="crop_report", frozen=True)
    crop_name: str = Field(..., min_length=1, description='e.g., "Aman paddy", "jute", "wheat".')
    area_hectares: float | None = Field(default=None, ge=0)
    yield_value: float | None = Field(
        default=None,
        ge=0,
        description="Numeric value. Units captured in yield_unit.",
    )
    yield_unit: str | None = Field(
        default=None,
        description='Verbatim unit (e.g., "tonnes per hectare", "lakh tonnes").',
    )
    season: str | None = Field(
        default=None,
        description='Verbatim season name (e.g., "Aman", "Boro", "Rabi", "Kharif").',
    )
    production_year: int | None = Field(default=None, ge=1900, le=2100)
    location_text: str | None = None
    event_date_text: str | None = None
    summary: str = Field(..., min_length=1)
    evidence_spans: list[EvidenceText] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


class CrimeEvent(BaseModel):
    """One specific criminal incident."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    article_id: str = Field(..., min_length=1)
    event_type: Literal["crime"] = Field(default="crime", frozen=True)
    crime_subtype: CrimeSubtype
    victim_count: int | None = Field(default=None, ge=0)
    suspect_count: int | None = Field(default=None, ge=0)
    arrested_count: int | None = Field(default=None, ge=0)
    weapons: list[str] = Field(
        default_factory=list,
        description='Weapons or instruments explicitly mentioned (e.g., ["firearm", "knife"]).',
    )
    location_text: str | None = None
    event_date_text: str | None = None
    summary: str = Field(..., min_length=1)
    evidence_spans: list[EvidenceText] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


# --------------------------------------------------------------------------- #
# Per-type output wrappers
# --------------------------------------------------------------------------- #
#
# One per type — keeps the JSON schema clean (no discriminated union).
# Pass-2 may produce 0, 1, or many events from one article: e.g., a
# "Highway Police struggling" article yielded 5 distinct crime incidents
# in the Pass-1 dry-run.


class AccidentPass2Output(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(..., min_length=1)
    events: list[AccidentEvent] = Field(default_factory=list)


class DisasterPass2Output(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(..., min_length=1)
    events: list[DisasterEvent] = Field(default_factory=list)


class CropReportPass2Output(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(..., min_length=1)
    events: list[CropReport] = Field(default_factory=list)


class CrimePass2Output(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(..., min_length=1)
    events: list[CrimeEvent] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Type → Output model registry — used by Pass2Client to dispatch
# --------------------------------------------------------------------------- #

PASS2_OUTPUT_MODELS: dict[str, type[BaseModel]] = {
    "accident": AccidentPass2Output,
    "disaster": DisasterPass2Output,
    "crop_report": CropReportPass2Output,
    "crime": CrimePass2Output,
}
