from datetime import datetime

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
