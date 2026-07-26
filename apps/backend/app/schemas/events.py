from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict


class NewsEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_id: str | None
    article_id: int | None
    event_type: str
    event_subtype: str | None
    event_date: date | None
    event_date_confidence: Decimal | None
    country: str | None
    division: str | None
    district: str | None
    upazila: str | None
    location_text: str | None
    latitude: Decimal | None
    longitude: Decimal | None
    death_count: int | None
    injury_count: int | None
    arrest_count: int | None
    affected_count: int | None
    victim_count: int | None
    suspect_count: int | None
    vehicle_count: int | None
    money_amount: Decimal | None
    summary: str | None
    confidence: Decimal | None
    extraction_model: str | None
    member_count: int | None
    geonames_id: int | None
    source_publishers: list[str] | None
    members: list[dict[str, Any]] | None
    metrics: list[dict[str, Any]] | None
    created_at: datetime
    updated_at: datetime


class EventEntityRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_id: int
    article_id: int | None
    entity_type: str
    entity_name: str
    normalized_name: str | None
    role: str | None
    confidence: Decimal | None
    created_at: datetime


class EventEvidenceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_id: int
    article_id: int | None
    field_name: str | None
    extracted_value: str | None
    evidence_sentence: str | None
    confidence: Decimal | None
    created_at: datetime
