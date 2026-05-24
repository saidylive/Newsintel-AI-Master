"""Tests for ``newsintel_staging.pipeline.verify``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.verify import (
    NUMERIC_BOUNDS,
    _normalized_to_original_offset,
    _resolve_spans,
    verify_pass2_events,
    write_verified_parquet,
)


# --------------------------------------------------------------------------- #
# _resolve_spans — the core span-finder
# --------------------------------------------------------------------------- #


def test_resolve_spans_exact_match_in_body() -> None:
    body = "On Monday morning a bus crashed on the highway. Three were killed."
    spans, failed = _resolve_spans(
        [{"field": "body", "text": "Three were killed."}],
        title="", body=body,
    )
    assert failed == []
    assert len(spans) == 1
    s = spans[0]
    assert s.field == "body"
    assert s.text == "Three were killed."
    assert body[s.start:s.end] == s.text


def test_resolve_spans_exact_match_in_title() -> None:
    title = "Bus crash kills 3 on Dhaka highway"
    spans, _ = _resolve_spans(
        [{"field": "title", "text": "Bus crash kills 3"}],
        title=title, body="",
    )
    assert len(spans) == 1
    assert spans[0].field == "title"
    assert title[spans[0].start:spans[0].end] == "Bus crash kills 3"


def test_resolve_spans_whitespace_normalized_fallback() -> None:
    body = "On Monday morning,    a bus\n\ncrashed on the highway."
    # LLM returns the text with single spaces — should still find via fallback.
    spans, failed = _resolve_spans(
        [{"field": "body", "text": "a bus crashed on the highway"}],
        title="", body=body,
    )
    assert failed == []
    assert len(spans) == 1
    # The resolved span covers the actual whitespace-preserved substring.
    assert "a bus" in body[spans[0].start:spans[0].end]
    assert "crashed on the highway" in body[spans[0].start:spans[0].end]


def test_resolve_spans_hallucinated_text_lands_in_failed() -> None:
    body = "A perfectly ordinary news article about nothing interesting."
    spans, failed = _resolve_spans(
        [{"field": "body", "text": "Three astronauts landed on Mars yesterday."}],
        title="", body=body,
    )
    assert spans == []
    assert failed == ["Three astronauts landed on Mars yesterday."]


def test_resolve_spans_invalid_field_marked_failed() -> None:
    spans, failed = _resolve_spans(
        [{"field": "summary", "text": "whatever"}],
        title="x", body="y",
    )
    assert spans == []
    assert "whatever" in failed


def test_resolve_spans_handles_mixed_results() -> None:
    body = "Sentence one. Sentence two."
    spans, failed = _resolve_spans(
        [
            {"field": "body", "text": "Sentence one."},
            {"field": "body", "text": "Hallucinated sentence."},
            {"field": "body", "text": "Sentence two."},
        ],
        title="", body=body,
    )
    assert len(spans) == 2
    assert failed == ["Hallucinated sentence."]


# --------------------------------------------------------------------------- #
# _normalized_to_original_offset — small but tricky
# --------------------------------------------------------------------------- #


def test_normalized_to_original_offset_no_whitespace_change() -> None:
    s = "hello world"
    # Normalized = original here, so offsets line up exactly.
    assert _normalized_to_original_offset(s, 0) == 0
    assert _normalized_to_original_offset(s, 6) == 6
    assert _normalized_to_original_offset(s, 11) == 11  # end


def test_normalized_to_original_offset_collapses_runs() -> None:
    s = "hello    world"  # 4 spaces collapse to 1
    # Normalized: "hello world" — 'w' at norm_pos=6, original 'w' at 9.
    assert _normalized_to_original_offset(s, 6) == 9


# --------------------------------------------------------------------------- #
# verify_pass2_events — end-to-end
# --------------------------------------------------------------------------- #


def _articles_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"article_id": "a1", "title": "Bus crash kills 3", "body": "Three were killed in a bus crash."},
        {"article_id": "a2", "title": "Cyclone in Khulna",  "body": "A cyclone hit Khulna yesterday, affecting 10000 families."},
    ])


def _event_row(*, aid: str, et: str, ev: dict) -> dict:
    return {"article_id": aid, "event_index": 0, "event": ev, "event_type": et}


def _accident_event(text: str, **counts) -> dict:
    return {
        "article_id": "a1",
        "event_type": "accident",
        "accident_subtype": "road",
        "death_count": counts.get("death_count"),
        "injury_count": counts.get("injury_count"),
        "missing_count": counts.get("missing_count"),
        "vehicles_involved": [],
        "location_text": None,
        "event_date_text": None,
        "summary": "summary",
        "evidence_spans": [{"field": "body", "text": text}],
        "confidence": 0.9,
    }


def _disaster_event(text: str, **counts) -> dict:
    return {
        "article_id": "a2",
        "event_type": "disaster",
        "disaster_subtype": "cyclone",
        "affected_count": counts.get("affected_count"),
        "death_count": counts.get("death_count"),
        "injury_count": counts.get("injury_count"),
        "displaced_count": counts.get("displaced_count"),
        "damage_amount_text": None,
        "damage_currency": None,
        "location_text": None,
        "event_date_text": None,
        "summary": "summary",
        "evidence_spans": [{"field": "body", "text": text}],
        "confidence": 0.95,
    }


def test_verify_passes_clean_event() -> None:
    ev = _accident_event("Three were killed in a bus crash.", death_count=3)
    df_in = pd.DataFrame([_event_row(aid="a1", et="accident", ev=ev)])
    df_out, report = verify_pass2_events(df_in, _articles_fixture())

    assert len(df_out) == 1
    row = df_out.iloc[0]
    assert row["verification_status"] == "passed"
    assert len(row["evidence_source_spans"]) == 1
    assert row["failed_evidence_texts"] == []
    assert row["range_warnings"] == []
    assert report.input_events == 1
    assert report.passed == 1
    assert report.passed_with_warnings == 0
    assert report.span_resolution_rate == 1.0


def test_verify_drops_missing_article() -> None:
    ev = _accident_event("anything", death_count=1)
    ev["article_id"] = "ghost"
    df_in = pd.DataFrame([_event_row(aid="ghost", et="accident", ev=ev)])
    df_out, report = verify_pass2_events(df_in, _articles_fixture())
    assert df_out.empty
    assert report.dropped_missing_article == 1
    assert report.passed == 0


def test_verify_drops_event_with_all_hallucinated_spans() -> None:
    ev = _accident_event("Never said in the article.", death_count=1)
    df_in = pd.DataFrame([_event_row(aid="a1", et="accident", ev=ev)])
    df_out, report = verify_pass2_events(df_in, _articles_fixture())
    assert df_out.empty
    assert report.dropped_no_spans_resolved == 1


def test_verify_keeps_event_with_partial_span_resolution() -> None:
    ev = _accident_event("Three were killed in a bus crash.", death_count=2)
    ev["evidence_spans"] = [
        {"field": "body", "text": "Three were killed in a bus crash."},
        {"field": "body", "text": "Hallucinated sentence that doesn't exist."},
    ]
    df_in = pd.DataFrame([_event_row(aid="a1", et="accident", ev=ev)])
    df_out, _ = verify_pass2_events(df_in, _articles_fixture())
    assert len(df_out) == 1
    row = df_out.iloc[0]
    assert len(row["evidence_source_spans"]) == 1
    assert len(row["failed_evidence_texts"]) == 1
    assert row["verification_status"] == "passed"  # no range warnings


def test_verify_flags_range_warnings_without_dropping() -> None:
    # death_count=99999 is way above the accident bound (1000).
    ev = _accident_event("Three were killed in a bus crash.", death_count=99999)
    df_in = pd.DataFrame([_event_row(aid="a1", et="accident", ev=ev)])
    df_out, report = verify_pass2_events(df_in, _articles_fixture())
    assert len(df_out) == 1  # NOT dropped
    row = df_out.iloc[0]
    assert row["verification_status"] == "passed_with_warnings"
    assert any("death_count=99999" in w for w in row["range_warnings"])
    assert report.passed_with_warnings == 1
    assert "accident.death_count" in report.range_warnings_by_field
    assert report.range_warnings_by_field["accident.death_count"] == 1


def test_verify_disaster_large_numbers_are_legitimate() -> None:
    # disaster.affected_count up to 100M is allowed; 50k should pass cleanly.
    ev = _disaster_event(
        "A cyclone hit Khulna yesterday, affecting 10000 families.",
        affected_count=50_000,
    )
    df_in = pd.DataFrame([_event_row(aid="a2", et="disaster", ev=ev)])
    df_out, report = verify_pass2_events(df_in, _articles_fixture())
    assert df_out.iloc[0]["verification_status"] == "passed"
    assert report.passed == 1


def test_verify_mixed_input_produces_correct_counts() -> None:
    ev_ok = _accident_event("Three were killed in a bus crash.", death_count=3)
    ev_warn = _accident_event("Three were killed in a bus crash.", death_count=9999)
    ev_hallu = _accident_event("This phrase is not in the article.", death_count=1)
    ev_ghost = _accident_event("anything", death_count=1)
    ev_ghost["article_id"] = "ghost"
    df_in = pd.DataFrame([
        _event_row(aid="a1", et="accident", ev=ev_ok),
        _event_row(aid="a1", et="accident", ev=ev_warn),
        _event_row(aid="a1", et="accident", ev=ev_hallu),
        _event_row(aid="ghost", et="accident", ev=ev_ghost),
    ])
    df_out, report = verify_pass2_events(df_in, _articles_fixture())

    assert report.input_events == 4
    assert report.passed == 1
    assert report.passed_with_warnings == 1
    assert report.dropped_no_spans_resolved == 1
    assert report.dropped_missing_article == 1
    assert len(df_out) == 2  # ok + warn kept
    assert report.span_resolution_rate == round(2 / 3, 4)  # 2 with spans / (2+1 spans-attempted)


def test_verify_raises_on_missing_required_columns() -> None:
    bad = pd.DataFrame({"foo": [1]})
    with pytest.raises(ValueError, match="missing required columns"):
        verify_pass2_events(bad, _articles_fixture())


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_write_verified_parquet_round_trip(tmp_path: Path) -> None:
    ev = _accident_event("Three were killed in a bus crash.", death_count=3)
    df_in = pd.DataFrame([_event_row(aid="a1", et="accident", ev=ev)])
    df_out, _ = verify_pass2_events(df_in, _articles_fixture())
    out = tmp_path / "subdir" / "08_verified.parquet"
    write_verified_parquet(df_out, out)
    back = pd.read_parquet(out)
    assert back.shape == df_out.shape
    assert back.iloc[0]["verification_status"] == "passed"


# --------------------------------------------------------------------------- #
# Config sanity
# --------------------------------------------------------------------------- #


def test_numeric_bounds_cover_all_four_types() -> None:
    assert set(NUMERIC_BOUNDS) == {"accident", "disaster", "crime", "crop_report"}
