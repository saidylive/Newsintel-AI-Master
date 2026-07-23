from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class ArticleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    external_id: str | None
    source: str | None
    source_type: str | None
    title: str | None
    body: str
    url: str | None
    section: str | None
    author: str | None
    tags: list[str] | None
    language: str | None
    published_at: datetime | None
    published_text: str | None
    word_count: int | None
    content_hash: str
    raw_payload: dict | None
    created_at: datetime
    updated_at: datetime


# ── Article list ────────────────────────────────────────────────────────────

class ArticleListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    external_id: str | None
    title: str | None
    source: str | None
    language: str | None
    published_at: datetime | None
    word_count: int | None
    created_at: datetime
    pipeline_status: str  # log status or "unprocessed"
    pipeline_stage: str | None
    events_count: int


class ArticleListResponse(BaseModel):
    items: list[ArticleListItem]
    total: int
    page: int
    limit: int
    pages: int


# ── Article detail ──────────────────────────────────────────────────────────

class PipelineLogDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    article_id: int
    status: str
    last_stage: str | None
    prefilter_types: list[str] | None
    pass1_event_types: list[str] | None
    events_saved: int
    error_message: str | None
    processing_ms: int | None
    updated_at: datetime


class EventEntityDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    entity_type: str
    entity_name: str
    normalized_name: str | None
    role: str | None
    confidence: Decimal | None


class EventEvidenceDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    field_name: str | None
    extracted_value: str | None
    evidence_sentence: str | None
    confidence: Decimal | None


class EventDetail(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    article_id: int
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
    affected_count: int | None
    victim_count: int | None
    suspect_count: int | None
    arrest_count: int | None
    vehicle_count: int | None
    money_amount: Decimal | None
    summary: str | None
    confidence: Decimal | None
    extraction_model: str | None
    created_at: datetime
    entities: list[EventEntityDetail]
    evidence: list[EventEvidenceDetail]


class ArticleDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    external_id: str | None
    source: str | None
    source_type: str | None
    title: str | None
    body: str
    url: str | None
    section: str | None
    author: str | None
    tags: list[str] | None
    language: str | None
    published_at: datetime | None
    published_text: str | None
    word_count: int | None
    content_hash: str
    raw_payload: dict | None
    created_at: datetime
    updated_at: datetime
    pipeline_log: PipelineLogDetail | None
    events: list[EventDetail]


class ArticleImportSummary(BaseModel):
    imported_count: int
    skipped_duplicate_count: int
    skipped_missing_body_count: int
    total_rows: int


class ArticleImportRequest(BaseModel):
    file_path: str
    file_type: str


class UnifiedArticleImportSummary(BaseModel):
    total_rows: int
    inserted: int
    duplicates: int
    failed: int
    failed_rows_sample: list[dict]
