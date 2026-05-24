"""Shared fixtures for ``newsintel_staging`` tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


# Mirrors the seven columns of the real Kaggle CSV. Exercises:
# - happy-path rows from two real publishers
# - a null publisher (defaulted to "unknown" by ingest)
# - a 12-hour AM/PM datetime variant in `publish_date`
# - an empty url (forces article_id fallback)
_TINY_ROWS: list[dict] = [
    {
        "Unnamed: 0": 0,
        "title": "Govt employees may trade shares",
        "text": "The public administration ministry is likely to allow officials to trade.",
        "publish_date": "2024-07-02 18:00:00",
        "urls": "https://www.thedailystar.net/news/example-1",
        "news_collection_time": "2024-07-03 08:29:46",
        "publisher": "thedailystar",
    },
    {
        "Unnamed: 0": 1,
        "title": "Loans at fixed rates",
        "text": "The government aims to borrow more from the domestic sector at fixed rates.",
        "publish_date": "2024-07-02 18:00:00",
        "urls": "https://www.thefinancialexpress.com.bd/example-2",
        "news_collection_time": "2024-07-03 08:29:47",
        "publisher": "thefinancialexpress",
    },
    {
        "Unnamed: 0": 2,
        "title": "Unattributed wire piece",
        "text": "Reuters reports on local elections held in three districts yesterday.",
        "publish_date": "2024-06-15 09:30:00",
        "urls": "https://example.bd/wire-3",
        "news_collection_time": "2024-06-15 12:00:00",
        "publisher": None,  # → should become "unknown"
    },
    {
        "Unnamed: 0": 3,
        "title": "AM/PM-format datetime",
        "text": "An older scrape with the 12-hour clock format in publish_date.",
        "publish_date": "1/1/2019 04:30:00 PM",
        "urls": "https://www.thedailystar.net/news/example-4",
        "news_collection_time": "2019-01-02 10:00:00",
        "publisher": "thedailystar",
    },
    {
        "Unnamed: 0": 4,
        "title": "Article with missing url field",
        "text": "Body text without a url; article_id should fall back to title|source hash.",
        "publish_date": "2024-08-10 14:00:00",
        "urls": "",  # empty url → triggers article_id fallback
        "news_collection_time": "2024-08-10 14:30:00",
        "publisher": "daily-sun",
    },
]


@pytest.fixture()
def tiny_raw_rows() -> list[dict]:
    """Return a fresh deep-ish copy of the canonical 5-row test fixture."""
    return [dict(row) for row in _TINY_ROWS]


@pytest.fixture()
def tiny_raw_df(tiny_raw_rows: list[dict]) -> pd.DataFrame:
    """The 5-row test fixture as a DataFrame with the real Kaggle columns."""
    return pd.DataFrame(tiny_raw_rows)


@pytest.fixture()
def tiny_raw_csv(tmp_path: Path, tiny_raw_df: pd.DataFrame) -> Path:
    """Write the fixture to a tmp CSV and return its path."""
    out = tmp_path / "tiny_kaggle.csv"
    tiny_raw_df.to_csv(out, index=False)
    return out
