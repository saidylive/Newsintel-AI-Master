"""Canonical article schema — the staging-pipeline article-of-record."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CanonicalArticle(BaseModel):
    """One normalized news article ready for the staging pipeline.

    Produced by ``newsintel_staging.pipeline.ingest`` from the raw Kaggle
    CSV row. Every downstream stage (clean, Pass-1, Pass-2, verify,
    location resolution, clustering) operates on rows that conform to
    this schema.

    Notes
    -----
    - ``body`` is allowed to be the empty string here. Notebook 02 is the
      stage that drops empty/short bodies; this stage's job is normalize,
      not filter (see ``data/staging/README.md``).
    - ``source`` defaults to ``"unknown"`` upstream when the raw row's
      ``publisher`` is null (design Q11). This schema doesn't apply that
      default — the ingest function does.
    - ``article_id`` must be deterministic across runs so re-running the
      pipeline produces stable joins between artifacts.
    """

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(
        ...,
        min_length=1,
        description="Stable, deterministic identifier (e.g. 'kaggle__<md5(url)[:16]>').",
    )
    title: str = Field(..., description="Article headline as published.")
    body: str = Field(
        ...,
        description="Article body text. Empty strings are allowed at this stage; notebook 02 filters them.",
    )
    url: str = Field(..., description="Source URL.")
    source: str = Field(
        ...,
        min_length=1,
        description="Publisher slug. Defaults to 'unknown' when the raw row's publisher is null.",
    )
    published_at: datetime | None = Field(
        None,
        description="Reported publication time, timezone-aware UTC. ``None`` when unparseable.",
    )
    collected_at: datetime | None = Field(
        None,
        description="When the article was scraped, timezone-aware UTC. ``None`` when unparseable.",
    )
    language: Literal["en", "bn"] = Field(
        "en",
        description="ISO 639-1 language code. 'en' for English, 'bn' for Bengali.",
    )
    body_hash: str = Field(
        ...,
        min_length=32,
        max_length=32,
        description="MD5 of the raw body text (32 hex chars). Used by notebook 02 for dedup.",
    )
    word_count: int = Field(
        ...,
        ge=0,
        description="Whitespace-split token count of the body.",
    )
