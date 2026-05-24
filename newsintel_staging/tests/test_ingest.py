"""Tests for ``newsintel_staging.pipeline.ingest``."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.ingest import (
    DEFAULT_PUBLISHER,
    canonical_to_dataframe,
    load_kaggle_csv,
    normalize_to_canonical,
    write_canonical_parquet,
)
from newsintel_staging.schemas.article import CanonicalArticle


# --------------------------------------------------------------------------- #
# load_kaggle_csv
# --------------------------------------------------------------------------- #


def test_load_kaggle_csv_happy_path(tiny_raw_csv: Path) -> None:
    df = load_kaggle_csv(tiny_raw_csv)
    assert len(df) == 5
    assert {"title", "text", "publish_date", "urls", "news_collection_time", "publisher"} <= set(df.columns)


def test_load_kaggle_csv_raises_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_kaggle_csv(tmp_path / "does-not-exist.csv")


def test_load_kaggle_csv_raises_on_missing_columns(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"title": ["x"], "body": ["y"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        load_kaggle_csv(bad)


# --------------------------------------------------------------------------- #
# normalize_to_canonical
# --------------------------------------------------------------------------- #


def test_normalize_preserves_row_count(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    assert len(records) == len(tiny_raw_df)


def test_normalize_renames_columns_correctly(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    first = records[0]
    raw = tiny_raw_df.iloc[0]
    assert first.title == raw["title"]
    assert first.body == raw["text"]            # text → body
    assert first.url == raw["urls"]              # urls → url
    assert first.source == raw["publisher"]      # publisher → source
    assert first.language == "en"


def test_normalize_null_publisher_defaults_to_unknown(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    # Row 2 has publisher=None in the fixture.
    assert records[2].source == DEFAULT_PUBLISHER == "unknown"
    # And rows with a real publisher are untouched.
    assert records[0].source == "thedailystar"
    assert records[1].source == "thefinancialexpress"


def test_normalize_parses_iso_and_ampm_datetimes(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)

    # Row 0: ISO format → tz-aware UTC datetime.
    assert records[0].published_at is not None
    assert str(records[0].published_at.tzinfo) == "UTC"
    assert records[0].published_at.year == 2024

    # Row 3: 12-hour AM/PM format → also parsed.
    assert records[3].published_at is not None
    assert records[3].published_at.year == 2019
    assert records[3].published_at.hour == 16  # 04:30 PM


def test_normalize_body_hash_is_md5_of_body(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    for rec, raw in zip(records, tiny_raw_df.itertuples(index=False), strict=True):
        expected = hashlib.md5(raw.text.encode("utf-8")).hexdigest()
        assert rec.body_hash == expected
        assert len(rec.body_hash) == 32


def test_normalize_word_count_matches_split(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    for rec, raw in zip(records, tiny_raw_df.itertuples(index=False), strict=True):
        assert rec.word_count == len(raw.text.split())


def test_normalize_article_id_is_deterministic(tiny_raw_df: pd.DataFrame) -> None:
    first_run = normalize_to_canonical(tiny_raw_df)
    second_run = normalize_to_canonical(tiny_raw_df)
    assert [r.article_id for r in first_run] == [r.article_id for r in second_run]
    # Format: 'kaggle__' + 16 hex chars.
    for r in first_run:
        assert r.article_id.startswith("kaggle__")
        assert len(r.article_id) == len("kaggle__") + 16


def test_normalize_article_id_falls_back_when_url_missing(tiny_raw_df: pd.DataFrame) -> None:
    # Row 4 has an empty url; article_id should still be produced (title+source fallback).
    records = normalize_to_canonical(tiny_raw_df)
    assert records[4].article_id.startswith("kaggle__")
    # Different from any row that has a real url.
    other_ids = {r.article_id for i, r in enumerate(records) if i != 4}
    assert records[4].article_id not in other_ids


def test_normalize_returns_validated_models(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    assert all(isinstance(r, CanonicalArticle) for r in records)


# --------------------------------------------------------------------------- #
# canonical_to_dataframe
# --------------------------------------------------------------------------- #


def test_canonical_to_dataframe_empty_returns_empty_with_columns() -> None:
    df = canonical_to_dataframe([])
    assert df.empty
    assert set(df.columns) == set(CanonicalArticle.model_fields.keys())


def test_canonical_to_dataframe_columns_match_schema(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    df = canonical_to_dataframe(records)
    assert set(df.columns) == set(CanonicalArticle.model_fields.keys())
    assert len(df) == len(records)


def test_canonical_to_dataframe_datetime_columns_are_utc(tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    df = canonical_to_dataframe(records)
    for col in ("published_at", "collected_at"):
        non_null = df[col].dropna()
        if not non_null.empty:
            assert non_null.dt.tz is not None
            assert str(non_null.dt.tz) == "UTC"


# --------------------------------------------------------------------------- #
# write_canonical_parquet (round-trip)
# --------------------------------------------------------------------------- #


def test_write_canonical_parquet_round_trip(tmp_path: Path, tiny_raw_df: pd.DataFrame) -> None:
    records = normalize_to_canonical(tiny_raw_df)
    df_in = canonical_to_dataframe(records)
    out = tmp_path / "subdir" / "01_canonical.parquet"  # exercises mkdir
    written = write_canonical_parquet(df_in, out)

    assert written == out
    assert out.exists()

    df_back = pd.read_parquet(out)
    assert df_back.shape == df_in.shape
    assert list(df_back.columns) == list(df_in.columns)
    # article_ids round-trip cleanly.
    assert df_back["article_id"].tolist() == df_in["article_id"].tolist()
