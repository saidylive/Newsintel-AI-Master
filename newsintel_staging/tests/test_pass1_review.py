"""Tests for ``newsintel_staging.pipeline.pass1_review``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.pass1_review import (
    TARGET_TYPES,
    Pass1FilterReport,
    filter_pass1_to_targets,
    write_pass1_filtered_parquet,
)


def _row(
    aid: str,
    *,
    no_event: bool,
    acc: bool = False,
    dis: bool = False,
    crp: bool = False,
    crm: bool = False,
    conf: float | None = 0.9,
) -> dict:
    """Build one Pass-1-output-shaped row."""
    types = []
    if acc: types.append("accident")
    if dis: types.append("disaster")
    if crp: types.append("crop_report")
    if crm: types.append("crime")
    return {
        "article_id": aid,
        "no_event": no_event,
        "events": [],  # not used by the filter
        "event_types": types,
        "has_accident": acc,
        "has_disaster": dis,
        "has_crop_report": crp,
        "has_crime": crm,
        "top_confidence": conf if not no_event else None,
    }


# --------------------------------------------------------------------------- #
# Empty / shape-only
# --------------------------------------------------------------------------- #


def test_filter_empty_returns_empty_with_zero_counts() -> None:
    df_in = pd.DataFrame(columns=[
        "article_id", "no_event", "events", "event_types",
        "has_accident", "has_disaster", "has_crop_report", "has_crime",
        "top_confidence",
    ])
    df_out, report = filter_pass1_to_targets(df_in)
    assert df_out.empty
    assert report.input_rows == 0
    assert report.rows_kept_target_event == 0
    assert report.rows_dropped_no_event == 0
    assert all(v == 0 for v in report.per_type_counts.values())
    assert report.multi_type_count == 0


def test_filter_raises_when_required_columns_missing() -> None:
    bad = pd.DataFrame({"article_id": ["x"], "no_event": [False]})
    with pytest.raises(ValueError, match="missing required columns"):
        filter_pass1_to_targets(bad)


# --------------------------------------------------------------------------- #
# Filtering correctness
# --------------------------------------------------------------------------- #


def test_filter_drops_no_event_rows() -> None:
    df_in = pd.DataFrame([
        _row("keep-1", no_event=False, acc=True),
        _row("drop-1", no_event=True),
        _row("keep-2", no_event=False, dis=True),
        _row("drop-2", no_event=True),
    ])
    df_out, report = filter_pass1_to_targets(df_in)

    assert set(df_out["article_id"]) == {"keep-1", "keep-2"}
    assert report.input_rows == 4
    assert report.rows_dropped_no_event == 2
    assert report.rows_kept_target_event == 2
    report.assert_balanced()


def test_filter_preserves_input_columns() -> None:
    df_in = pd.DataFrame([_row("keep-1", no_event=False, acc=True)])
    df_out, _ = filter_pass1_to_targets(df_in)
    assert set(df_out.columns) == set(df_in.columns)


def test_filter_resets_index() -> None:
    df_in = pd.DataFrame([
        _row("a", no_event=True),
        _row("b", no_event=False, crm=True),
        _row("c", no_event=True),
        _row("d", no_event=False, acc=True),
    ])
    df_out, _ = filter_pass1_to_targets(df_in)
    assert list(df_out.index) == [0, 1]


# --------------------------------------------------------------------------- #
# Per-type counts
# --------------------------------------------------------------------------- #


def test_per_type_counts_match_has_columns() -> None:
    df_in = pd.DataFrame([
        _row("a", no_event=False, acc=True),
        _row("b", no_event=False, acc=True, dis=True),  # multi-type
        _row("c", no_event=False, dis=True),
        _row("d", no_event=False, crp=True),
        _row("e", no_event=False, crm=True),
        _row("f", no_event=True),  # dropped
    ])
    _, report = filter_pass1_to_targets(df_in)

    assert report.per_type_counts == {
        "accident": 2,    # a, b
        "disaster": 2,    # b, c
        "crop_report": 1, # d
        "crime": 1,       # e
    }
    # Each type has exactly one article that has ONLY that type.
    assert report.per_type_only_counts == {
        "accident": 1,    # a
        "disaster": 1,    # c
        "crop_report": 1, # d
        "crime": 1,       # e
    }
    assert report.multi_type_count == 1  # b


def test_multi_type_count_handles_three_way_overlap() -> None:
    df_in = pd.DataFrame([
        _row("triple", no_event=False, acc=True, dis=True, crp=True),
        _row("solo",   no_event=False, crm=True),
    ])
    _, report = filter_pass1_to_targets(df_in)
    assert report.multi_type_count == 1
    assert report.per_type_only_counts["crime"] == 1
    assert all(report.per_type_only_counts[t] == 0 for t in ("accident", "disaster", "crop_report"))


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_write_pass1_filtered_parquet_round_trip(tmp_path: Path) -> None:
    df_in = pd.DataFrame([
        _row("a", no_event=False, acc=True),
        _row("b", no_event=False, crm=True),
    ])
    filtered, _ = filter_pass1_to_targets(df_in)
    out = tmp_path / "subdir" / "04_pass1_filtered.parquet"
    written = write_pass1_filtered_parquet(filtered, out)
    assert written == out
    df_back = pd.read_parquet(out)
    assert df_back.shape == filtered.shape
    assert set(df_back["article_id"]) == {"a", "b"}


def test_report_assert_balanced_raises_on_mismatch() -> None:
    bad = Pass1FilterReport(
        input_rows=10, rows_dropped_no_event=3, rows_kept_target_event=5,
        per_type_counts={t: 0 for t in TARGET_TYPES},
        per_type_only_counts={t: 0 for t in TARGET_TYPES},
        multi_type_count=0,
    )
    with pytest.raises(AssertionError, match="unbalanced"):
        bad.assert_balanced()
