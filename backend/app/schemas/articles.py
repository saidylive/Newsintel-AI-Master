from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ArticleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    external_id: str | None
    source: str | None
    title: str | None
    body: str
    url: str | None
    language: str | None
    published_at: datetime | None
    content_hash: str
    created_at: datetime


class ArticleImportSummary(BaseModel):
    imported_count: int
    skipped_duplicate_count: int
    skipped_missing_body_count: int
    total_rows: int
