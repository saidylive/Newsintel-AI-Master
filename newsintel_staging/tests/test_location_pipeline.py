"""Tests for ``newsintel_staging.pipeline.location``. Uses a stub gazetteer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.location import (
    LocationReport,
    resolve_locations_for_events,
    write_located_parquet,
)
from newsintel_staging.schemas.base import LocationMention


class _StubGazetteer:
    """Maps location_text strings to canned LocationMentions for testing."""

    def __init__(self, responses: dict[str, LocationMention]) -> None:
        self.responses = responses

    def resolve(self, text: str) -> LocationMention:
        return self.responses.get(text, LocationMention(raw_text=text, unresolved_reason="no_match"))


def _ev_row(aid: str, et: str, loc_text: str | None) -> dict:
    return {
        "article_id": aid,
        "event_index": 0,
        "event_type": et,
        "event": {
            "article_id": aid,
            "event_type": et,
            "location_text": loc_text,
            "summary": "stub",
            "evidence_spans": [],
            "confidence": 0.9,
        },
    }


def _ok_dhaka() -> LocationMention:
    return LocationMention(
        raw_text="Dhaka",
        geonames_id=1185241,
        matched_name="Dhaka",
        feature_code="PPLC",
        country="BD",
        division="Dhaka Division",
        latitude=23.71,
        longitude=90.41,
        match_score=1.0,
    )


def _ok_tangail_fuzzy() -> LocationMention:
    return LocationMention(
        raw_text="Tangial",  # misspelled input
        geonames_id=1336135,
        matched_name="Tangail",
        feature_code="ADM2",
        country="BD",
        division="Dhaka Division",
        district="Tangail",
        latitude=24.25,
        longitude=89.92,
        match_score=0.92,
    )


# --------------------------------------------------------------------------- #
# resolve_locations_for_events
# --------------------------------------------------------------------------- #


def test_resolve_skips_events_without_location_text() -> None:
    gz = _StubGazetteer({})
    df = pd.DataFrame([_ev_row("a1", "accident", None)])
    out, report = resolve_locations_for_events(df, gz)
    assert len(out) == 1
    assert out.iloc[0]["location_mention"] is None
    assert bool(out.iloc[0]["location_resolved"]) is False
    assert report.events_with_location_text == 0
    assert report.resolved_exact == report.resolved_fuzzy == report.unresolved == 0


def test_resolve_exact_match_counted_and_attached() -> None:
    gz = _StubGazetteer({"Dhaka": _ok_dhaka()})
    df = pd.DataFrame([_ev_row("a1", "accident", "Dhaka")])
    out, report = resolve_locations_for_events(df, gz)
    row = out.iloc[0]
    assert bool(row["location_resolved"]) is True
    mention = row["location_mention"]
    assert mention["geonames_id"] == 1185241
    assert mention["matched_name"] == "Dhaka"
    assert mention["latitude"] == 23.71
    assert report.resolved_exact == 1
    assert report.resolved_fuzzy == 0
    assert report.per_type_resolved == {"accident": 1}


def test_resolve_fuzzy_match_counted_separately() -> None:
    gz = _StubGazetteer({"Tangial": _ok_tangail_fuzzy()})
    df = pd.DataFrame([_ev_row("a1", "crime", "Tangial")])
    out, report = resolve_locations_for_events(df, gz)
    assert bool(out.iloc[0]["location_resolved"]) is True
    assert report.resolved_fuzzy == 1
    assert report.resolved_exact == 0


def test_resolve_unmatched_recorded_with_reason() -> None:
    gz = _StubGazetteer({})  # never matches
    df = pd.DataFrame([_ev_row("a1", "disaster", "Atlantis")])
    out, report = resolve_locations_for_events(df, gz)
    assert bool(out.iloc[0]["location_resolved"]) is False
    assert out.iloc[0]["location_mention"]["unresolved_reason"] == "no_match"
    assert report.unresolved == 1
    assert report.unresolved_reasons == {"no_match": 1}


def test_resolve_drops_match_outside_bd_bbox() -> None:
    # Stub returns a 'resolved' Kolkata at lat=22.57, lon=88.36 → INSIDE bbox
    # (BD bbox is generous: lat [20, 27], lon [88, 93]). Let's use a clearly outside point.
    kolkata = LocationMention(
        raw_text="London",
        geonames_id=2643743,
        matched_name="London",
        feature_code="PPLC",
        country="GB",
        latitude=51.5074,
        longitude=-0.1278,
        match_score=1.0,
    )
    gz = _StubGazetteer({"London": kolkata})
    df = pd.DataFrame([_ev_row("a1", "accident", "London")])
    out, report = resolve_locations_for_events(df, gz)
    row = out.iloc[0]
    assert bool(row["location_resolved"]) is False
    assert row["location_mention"]["unresolved_reason"] == "outside_bd_bbox"
    assert report.outside_bd_bbox == 1
    assert report.unresolved_reasons == {"outside_bd_bbox": 1}


def test_resolve_preserves_input_columns() -> None:
    gz = _StubGazetteer({"Dhaka": _ok_dhaka()})
    df = pd.DataFrame([_ev_row("a1", "accident", "Dhaka")])
    out, _ = resolve_locations_for_events(df, gz)
    assert set(df.columns) <= set(out.columns)
    assert {"location_mention", "location_resolved"} <= set(out.columns)


def test_resolve_mixed_input_produces_correct_aggregate_report() -> None:
    gz = _StubGazetteer({"Dhaka": _ok_dhaka(), "Tangial": _ok_tangail_fuzzy()})
    df = pd.DataFrame([
        _ev_row("a1", "accident", "Dhaka"),
        _ev_row("a2", "disaster", "Tangial"),
        _ev_row("a3", "crime", "Atlantis"),
        _ev_row("a4", "crop_report", None),
    ])
    out, report = resolve_locations_for_events(df, gz)
    assert len(out) == 4
    assert report.input_events == 4
    assert report.events_with_location_text == 3
    assert report.resolved_exact == 1
    assert report.resolved_fuzzy == 1
    assert report.unresolved == 1
    assert report.per_type_resolved == {"accident": 1, "disaster": 1}


def test_resolve_raises_on_missing_columns() -> None:
    bad = pd.DataFrame({"foo": [1]})
    gz = _StubGazetteer({})
    with pytest.raises(ValueError, match="missing required columns"):
        resolve_locations_for_events(bad, gz)


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_write_located_parquet_round_trip(tmp_path: Path) -> None:
    gz = _StubGazetteer({"Dhaka": _ok_dhaka()})
    df = pd.DataFrame([_ev_row("a1", "accident", "Dhaka")])
    out, _ = resolve_locations_for_events(df, gz)
    out_path = tmp_path / "subdir" / "09_located.parquet"
    write_located_parquet(out, out_path)
    back = pd.read_parquet(out_path)
    assert back.shape == out.shape
    assert bool(back.iloc[0]["location_resolved"]) is True
