from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EventType(StrEnum):
    road_accident = "road_accident"
    crime = "crime"
    fire_disaster = "fire_disaster"
    unknown = "unknown"


class EventLocation(BaseModel):
    country: str | None = None
    division: str | None = None
    district: str | None = None
    upazila: str | None = None
    location_text: str | None = None


class EventMetrics(BaseModel):
    death_count: int | None = Field(default=None, ge=0)
    injury_count: int | None = Field(default=None, ge=0)
    arrest_count: int | None = Field(default=None, ge=0)
    affected_count: int | None = Field(default=None, ge=0)
    victim_count: int | None = Field(default=None, ge=0)
    suspect_count: int | None = Field(default=None, ge=0)
    vehicle_count: int | None = Field(default=None, ge=0)
    money_amount: float | None = Field(default=None, ge=0)


class EventEntities(BaseModel):
    persons: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    vehicles: list[str] = Field(default_factory=list)
    weapons: list[str] = Field(default_factory=list)


class ExtractedEvent(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    event_type: EventType
    event_subtype: str | None = None
    event_date: str | None = None
    location: EventLocation = Field(default_factory=EventLocation)
    metrics: EventMetrics = Field(default_factory=EventMetrics)
    entities: EventEntities = Field(default_factory=EventEntities)
    summary: str | None = None
    evidence_sentences: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)

    @field_validator("evidence_sentences")
    @classmethod
    def remove_blank_evidence(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]


class ArticleEventExtractionResult(BaseModel):
    article_id: str
    has_event: bool
    events: list[ExtractedEvent] = Field(default_factory=list)
    rejection_reason: str | None = None

    @field_validator("events")
    @classmethod
    def require_events_when_has_event(
        cls, value: list[ExtractedEvent], info: Any
    ) -> list[ExtractedEvent]:
        if info.data.get("has_event") and not value:
            raise ValueError("events must contain at least one item when has_event is true")
        return value
