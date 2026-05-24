"""Tests for ``newsintel_staging.pipeline.clean``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.clean import (
    DedupReport,
    MIN_BODY_WORDS,
    clean_articles,
    clean_text,
    write_cleaned_parquet,
    write_dedup_report,
)
from newsintel_staging.pipeline.ingest import (
    canonical_to_dataframe,
    normalize_to_canonical,
)
from newsintel_staging.schemas.article import CanonicalArticle


# --------------------------------------------------------------------------- #
# Fixtures specific to clean (built on top of conftest.tiny_raw_df)
# --------------------------------------------------------------------------- #


@pytest.fixture()
def tiny_canonical_df(tiny_raw_df: pd.DataFrame) -> pd.DataFrame:
    """The 5-row Kaggle fixture normalized into a canonical DataFrame."""
    records = normalize_to_canonical(tiny_raw_df)
    return canonical_to_dataframe(records)


def _canonical_row(
    *,
    article_id: str,
    title: str = "headline",
    body: str = " ".join(["word"] * 60),
    url: str = "https://example.bd/x",
    source: str = "thedailystar",
    published_at: pd.Timestamp | None = None,
    collected_at: pd.Timestamp | None = None,
    body_hash: str = "0" * 32,
    word_count: int | None = None,
) -> dict:
    """Helper for building one canonical-schema row inline in a test."""
    return {
        "article_id": article_id,
        "title": title,
        "body": body,
        "url": url,
        "source": source,
        "published_at": published_at or pd.Timestamp("2024-01-01", tz="UTC"),
        "collected_at": collected_at or pd.Timestamp("2024-01-01", tz="UTC"),
        "language": "en",
        "body_hash": body_hash,
        "word_count": word_count if word_count is not None else len(body.split()),
    }


# --------------------------------------------------------------------------- #
# clean_text
# --------------------------------------------------------------------------- #


def test_clean_text_strips_c0_control_chars() -> None:
    assert clean_text("hi\x00there\x07friend\x1f!") == "hitherefriend!"


def test_clean_text_keeps_tab_newline_cr() -> None:
    # \r is normalized to \n; \t collapses with spaces.
    assert clean_text("a\tb\nc\r\nd") == "a b\nc\nd"


def test_clean_text_collapses_horizontal_whitespace() -> None:
    assert clean_text("hello   \t  world") == "hello world"


def test_clean_text_collapses_runs_of_three_or_more_newlines() -> None:
    assert clean_text("para1\n\n\n\npara2") == "para1\n\npara2"


def test_clean_text_preserves_single_blank_line() -> None:
    # Two newlines = paragraph break; should be preserved as-is.
    assert clean_text("para1\n\npara2") == "para1\n\npara2"


def test_clean_text_trims_lines_and_overall() -> None:
    assert clean_text("   foo  \n   bar  \n") == "foo\nbar"


def test_clean_text_empty_inputs() -> None:
    assert clean_text("") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_clean_text_nfc_normalizes_unicode() -> None:
    # 'é' as 'e' + combining acute (́) -> single codepoint.
    decomposed = "café"
    composed = clean_text(decomposed)
    assert composed == "café"
    assert len(composed) == 4


# --------------------------------------------------------------------------- #
# clean_articles -- happy path on the canonical fixture
# --------------------------------------------------------------------------- #


def test_clean_articles_returns_dataframe_and_report(tiny_canonical_df: pd.DataFrame) -> None:
    out_df, report = clean_articles(tiny_canonical_df)
    assert isinstance(out_df, pd.DataFrame)
    assert isinstance(report, DedupReport)
    assert report.input_rows == len(tiny_canonical_df)
    assert report.output_rows == len(out_df)


def test_clean_articles_recomputes_body_hash_after_cleaning() -> None:
    # A row with leading/trailing whitespace -- the body_hash must reflect
    # the cleaned body, not the input body.
    raw_body = "   real body text " + " ".join(["w"] * 60) + "   "
    df_in = pd.DataFrame(
        [
            _canonical_row(
                article_id="kaggle__aaaa",
                body=raw_body,
                body_hash="stale_hash_from_ingest",
            )
        ]
    )
    out_df, _ = clean_articles(df_in)

    cleaned_body = clean_text(raw_body)
    expected = hashlib.md5(cleaned_body.encode("utf-8")).hexdigest()
    assert out_df.loc[0, "body_hash"] == expected
    assert out_df.loc[0, "body_hash"] != "stale_hash_from_ingest"


def test_clean_articles_recomputes_word_count_after_cleaning() -> None:
    body = "  word " * 65  # 65 words after cleaning
    df_in = pd.DataFrame(
        [_canonical_row(article_id="kaggle__bbbb", body=body, word_count=1)]
    )
    out_df, _ = clean_articles(df_in)
    assert out_df.loc[0, "word_count"] == 65


def test_clean_articles_preserves_article_id_and_url(tiny_canonical_df: pd.DataFrame) -> None:
    out_df, _ = clean_articles(tiny_canonical_df)
    in_ids = set(tiny_canonical_df["article_id"])
    out_ids = set(out_df["article_id"])
    assert out_ids.issubset(in_ids)
    # No transformation on article_id / url -- they pass through untouched.
    assert "article_id" in out_df.columns
    assert "url" in out_df.columns


def test_clean_articles_preserves_canonical_schema(tiny_canonical_df: pd.DataFrame) -> None:
    out_df, _ = clean_articles(tiny_canonical_df)
    expected = set(CanonicalArticle.model_fields.keys())
    assert set(out_df.columns) == expected


def test_clean_articles_resets_index(tiny_canonical_df: pd.DataFrame) -> None:
    out_df, _ = clean_articles(tiny_canonical_df)
    assert list(out_df.index) == list(range(len(out_df)))


# --------------------------------------------------------------------------- #
# clean_articles -- drop behavior
# --------------------------------------------------------------------------- #


def test_clean_articles_drops_empty_bodies() -> None:
    df_in = pd.DataFrame(
        [
            _canonical_row(article_id="kaggle__a1", body="x " * 100),
            _canonical_row(article_id="kaggle__a2", body=""),
            _canonical_row(article_id="kaggle__a3", body="   \n\t  "),  # whitespace-only -> empty after clean
        ]
    )
    out_df, report = clean_articles(df_in)
    assert report.input_rows == 3
    assert report.dropped_empty_body == 2
    assert report.output_rows == 1
    assert (out_df["body"].str.len() > 0).all()


def test_clean_articles_drops_short_bodies() -> None:
    df_in = pd.DataFrame(
        [
            _canonical_row(article_id="kaggle__a1", body="too short body"),  # 3 words
            _canonical_row(article_id="kaggle__a2", body=" ".join(["w"] * 60)),  # 60 words
        ]
    )
    out_df, report = clean_articles(df_in, min_body_words=50)
    assert report.dropped_short_body == 1
    assert report.output_rows == 1
    assert (out_df["word_count"] >= 50).all()


def test_clean_articles_dedups_by_body_hash() -> None:
    body = " ".join(["repeated"] * 60)
    df_in = pd.DataFrame(
        [
            _canonical_row(article_id="kaggle__a1", body=body, url="https://a/1"),
            _canonical_row(article_id="kaggle__a2", body=body, url="https://a/2"),
            _canonical_row(article_id="kaggle__a3", body=body, url="https://a/3"),
            _canonical_row(article_id="kaggle__a4", body=" ".join(["other"] * 60)),
        ]
    )
    out_df, report = clean_articles(df_in)
    assert report.dropped_duplicate_body_hash == 2
    assert report.output_rows == 2
    # Keeps first.
    assert "kaggle__a1" in set(out_df["article_id"])
    # Output body_hashes are unique.
    assert out_df["body_hash"].is_unique


def test_clean_articles_drop_counts_sum_to_input_minus_output() -> None:
    df_in = pd.DataFrame(
        [
            _canonical_row(article_id="kaggle__a1", body=""),                          # empty
            _canonical_row(article_id="kaggle__a2", body="short body only"),          # short
            _canonical_row(article_id="kaggle__a3", body=" ".join(["w"] * 60)),       # kept
            _canonical_row(article_id="kaggle__a4", body=" ".join(["w"] * 60)),       # dupe of a3
        ]
    )
    out_df, report = clean_articles(df_in, min_body_words=50)
    total_dropped = (
        report.dropped_empty_body
        + report.dropped_short_body
        + report.dropped_duplicate_body_hash
    )
    assert report.input_rows - total_dropped == report.output_rows == len(out_df)


def test_clean_articles_records_min_body_words_in_report() -> None:
    df_in = pd.DataFrame([_canonical_row(article_id="kaggle__a1", body=" ".join(["w"] * 60))])
    _, report = clean_articles(df_in, min_body_words=42)
    assert report.min_body_words == 42


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #


def test_clean_articles_empty_input_returns_empty_with_report() -> None:
    df_in = pd.DataFrame(columns=list(CanonicalArticle.model_fields.keys()))
    out_df, report = clean_articles(df_in)
    assert out_df.empty
    assert report == DedupReport(
        input_rows=0,
        dropped_empty_body=0,
        dropped_short_body=0,
        dropped_duplicate_body_hash=0,
        output_rows=0,
        min_body_words=MIN_BODY_WORDS,
    )


def test_clean_articles_does_not_mutate_input(tiny_canonical_df: pd.DataFrame) -> None:
    snapshot = tiny_canonical_df.copy()
    _ = clean_articles(tiny_canonical_df)
    pd.testing.assert_frame_equal(tiny_canonical_df, snapshot)


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #


def test_write_cleaned_parquet_round_trip(tmp_path: Path, tiny_canonical_df: pd.DataFrame) -> None:
    out_df, _ = clean_articles(tiny_canonical_df, min_body_words=0)  # keep all rows for round-trip test
    out = tmp_path / "subdir" / "02_cleaned.parquet"
    written = write_cleaned_parquet(out_df, out)
    assert written == out
    df_back = pd.read_parquet(out)
    assert df_back.shape == out_df.shape
    assert list(df_back.columns) == list(out_df.columns)


def test_write_dedup_report_round_trip(tmp_path: Path) -> None:
    report = DedupReport(
        input_rows=100,
        dropped_empty_body=3,
        dropped_short_body=5,
        dropped_duplicate_body_hash=10,
        output_rows=82,
        min_body_words=50,
    )
    out = tmp_path / "subdir" / "02_report.json"
    written = write_dedup_report(report, out)
    assert written == out
    loaded = json.loads(out.read_text())
    assert loaded == report.to_dict()
    assert loaded["input_rows"] == 100
    assert loaded["output_rows"] == 82
