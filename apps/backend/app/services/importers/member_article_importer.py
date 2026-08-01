"""Import the article bodies referenced by promotion incidents into Postgres.

The event-detail view drills into each incident's *member* articles to show the
raw source text (with evidence highlights). Only those articles are needed — a
few thousand, not the ~685k cleaned corpus — so this imports exactly the set of
``article_id``s referenced by ``13_promotion_payload.parquet`` members, pulling
their bodies from ``02_cleaned_articles.parquet``.

The cleaned parquet is streamed in row-group batches (it is ~1.2 GB), so memory
stays bounded regardless of corpus size. Idempotent: articles already present
(matched on ``external_id``) are skipped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.paths import STAGING_DIR
from app.models import Article

DEFAULT_PAYLOAD = STAGING_DIR / "13_promotion_payload.parquet"
DEFAULT_ARTICLES = STAGING_DIR / "02_cleaned_articles.parquet"

_COLUMNS = [
    "article_id", "title", "body", "url", "source",
    "published_at", "language", "word_count", "body_hash",
]


@dataclass(frozen=True)
class MemberArticleImportResult:
    member_article_ids: int
    inserted: int
    skipped_existing: int
    missing_body: int
    not_found: int


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _member_ids(payload: Path) -> set[str]:
    df = pd.read_parquet(payload, columns=["members"])
    ids: set[str] = set()
    for members in df["members"]:
        seq = members.tolist() if hasattr(members, "tolist") else (members or [])
        for m in seq:
            aid = m.get("article_id")
            if aid:
                ids.add(str(aid))
    return ids


class MemberArticleImportService:
    def __init__(self, db: Session):
        self.db = db

    def import_member_articles(
        self,
        payload_source: str | Path | None = None,
        articles_source: str | Path | None = None,
        batch_size: int = 5000,
    ) -> MemberArticleImportResult:
        payload = Path(payload_source) if payload_source else DEFAULT_PAYLOAD
        articles = Path(articles_source) if articles_source else DEFAULT_ARTICLES
        for path in (payload, articles):
            if not path.exists():
                raise FileNotFoundError(f"Source not found: {path}")

        wanted = _member_ids(payload)
        # Already-imported external ids — skip them so re-runs are cheap.
        existing = {
            row for row in self.db.scalars(
                select(Article.external_id).where(Article.external_id.in_(wanted))
            )
        }

        inserted = missing_body = 0
        seen: set[str] = set()
        pf = pq.ParquetFile(articles)
        for batch in pf.iter_batches(batch_size=batch_size, columns=_COLUMNS):
            frame = batch.to_pandas()
            hit = frame[frame["article_id"].astype(str).isin(wanted)]
            for _, row in hit.iterrows():
                aid = str(row["article_id"])
                if aid in existing or aid in seen:
                    continue
                seen.add(aid)
                body = _clean(row["body"])
                if not body:
                    missing_body += 1
                    continue
                self.db.add(self._to_article(aid, row, body))
                inserted += 1
                if inserted % batch_size == 0:
                    self.db.flush()

        self.db.commit()
        return MemberArticleImportResult(
            member_article_ids=len(wanted),
            inserted=inserted,
            skipped_existing=len(existing),
            missing_body=missing_body,
            not_found=len(wanted) - len(existing) - len(seen),
        )

    @staticmethod
    def _to_article(external_id: str, row: Any, body: str) -> Article:
        published = _clean(row["published_at"])
        published_at: datetime | None = None
        if published is not None:
            ts = pd.to_datetime(published, errors="coerce", utc=True)
            published_at = None if pd.isna(ts) else ts.to_pydatetime()

        word_count = _clean(row["word_count"])
        # content_hash is unique + NOT NULL; the cleaned corpus already deduped
        # on body_hash, so reuse it (fall back to a body hash if absent).
        content_hash = _clean(row["body_hash"])
        if not content_hash:
            import hashlib

            content_hash = hashlib.sha256(str(body).encode("utf-8")).hexdigest()

        return Article(
            external_id=external_id,
            source=_clean(row["source"]),
            source_type="staging",
            title=_clean(row["title"]),
            body=str(body),
            url=_clean(row["url"]),
            language=_clean(row["language"]) or "bn",
            published_at=published_at,
            word_count=int(word_count) if word_count is not None else None,
            content_hash=str(content_hash),
        )
