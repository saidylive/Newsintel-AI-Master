"""Tests for ``newsintel_staging.pipeline.numbers``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.numbers import (
    locate_number_in_text,
    normalize_event_numbers,
    normalize_events_for_batch,
    parse_amount_text,
    write_normalized_parquet,
)


# --------------------------------------------------------------------------- #
# parse_amount_text — currency + multiplier parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("text,expected_value,expected_currency", [
    ("Tk 50 crore",      500_000_000.0, "BDT"),
    ("৳ 100 lakh",       10_000_000.0,  "BDT"),
    ("BDT 2 million",    2_000_000.0,   "BDT"),
    ("USD 2 million",    2_000_000.0,   "USD"),
    ("US$ 1.5 million",  1_500_000.0,   "USD"),
    ("$ 250",            250.0,         "USD"),
    ("Rs 1 crore",       10_000_000.0,  "INR"),
    ("1.5 crore taka",   15_000_000.0,  "BDT"),
    ("1,000",            1000.0,        None),  # plain number, comma-thousands
    ("3000 thousand",    3_000_000.0,   None),
    ("0.5 billion",      500_000_000.0, None),
])
def test_parse_amount_text_handles_common_forms(text, expected_value, expected_currency) -> None:
    result = parse_amount_text(text)
    assert result is not None, f"failed to parse {text!r}"
    value, currency = result
    assert value == expected_value
    assert currency == expected_currency


def test_parse_amount_text_returns_none_for_garbage() -> None:
    assert parse_amount_text("no number here") is None
    assert parse_amount_text("") is None


# --------------------------------------------------------------------------- #
# locate_number_in_text — span finder with word-boundary care
# --------------------------------------------------------------------------- #


def test_locate_integer_in_body() -> None:
    body = "Three were killed and 7 injured in the crash."
    span = locate_number_in_text(7, body)
    assert span is not None
    assert span.start == body.index("7")
    assert span.text == "7"


def test_locate_does_not_match_substring() -> None:
    body = "Section 30 of the law was invoked."
    # Looking for 3 should NOT match the "3" inside "30".
    span = locate_number_in_text(3, body)
    assert span is None


def test_locate_does_not_match_partial_decimal() -> None:
    body = "The cost was 1.36 lakh hectares."
    span = locate_number_in_text(1, body)
    # "1" is at the start of "1.36" — bounded regex should NOT match.
    assert span is None


def test_locate_finds_comma_thousand_form() -> None:
    body = "Approximately 1,250 people were affected."
    span = locate_number_in_text(1250, body)
    assert span is not None
    assert span.text == "1,250"


def test_locate_finds_float() -> None:
    body = "The yield was 1.36 tonnes per hectare."
    span = locate_number_in_text(1.36, body)
    assert span is not None
    assert span.text == "1.36"


def test_locate_returns_none_when_not_found() -> None:
    assert locate_number_in_text(99999, "no such number here") is None


def test_locate_handles_empty_inputs() -> None:
    assert locate_number_in_text(5, "") is None
    assert locate_number_in_text(None, "anything") is None


# --------------------------------------------------------------------------- #
# normalize_event_numbers — per-event field walking
# --------------------------------------------------------------------------- #


def _accident_event(**overrides) -> dict:
    return {
        "article_id": "a1",
        "event_type": "accident",
        "accident_subtype": "road",
        "death_count": None,
        "injury_count": None,
        "missing_count": None,
        "vehicles_involved": [],
        "location_text": None,
        "event_date_text": None,
        "summary": "stub",
        "evidence_spans": [],
        "confidence": 0.9,
        **overrides,
    }


def test_normalize_skips_null_count_fields() -> None:
    body = "Plain article."
    nvs = normalize_event_numbers(_accident_event(), "accident", body)
    assert nvs == []


def test_normalize_emits_numeric_value_for_each_populated_count() -> None:
    body = "Three were killed and 7 injured when a bus crashed."
    nvs = normalize_event_numbers(
        _accident_event(death_count=3, injury_count=7),
        "accident",
        body,
    )
    assert len(nvs) == 2
    by_field = {nv.field_name: nv for nv in nvs}
    assert by_field["death_count"].value == 3
    assert by_field["death_count"].unit == "people"
    # "Three" word-form isn't located (we only search digits), but "7" is.
    assert by_field["death_count"].located is False
    assert by_field["injury_count"].located is True
    assert by_field["injury_count"].span is not None
    assert by_field["injury_count"].span.text == "7"


def test_normalize_disaster_with_free_text_amount() -> None:
    body = "The cyclone caused damages estimated at Tk 50 crore in the affected region."
    ev = {
        "article_id": "d1",
        "event_type": "disaster",
        "disaster_subtype": "cyclone",
        "affected_count": None,
        "death_count": None,
        "injury_count": None,
        "displaced_count": None,
        "damage_amount_text": "Tk 50 crore",
        "damage_currency": "BDT",
        "location_text": None,
        "event_date_text": None,
        "summary": "stub",
        "evidence_spans": [],
        "confidence": 0.9,
    }
    nvs = normalize_event_numbers(ev, "disaster", body)
    assert len(nvs) == 1
    nv = nvs[0]
    assert nv.field_name == "damage_amount_text"
    assert nv.value == 500_000_000.0
    assert nv.unit == "BDT"
    # The body contains "50" — should be located.
    assert nv.located is True


def test_normalize_handles_unparseable_amount_with_zero_value() -> None:
    ev = {
        "article_id": "d2",
        "event_type": "disaster",
        "disaster_subtype": "cyclone",
        "affected_count": None,
        "death_count": None,
        "injury_count": None,
        "displaced_count": None,
        "damage_amount_text": "an undisclosed amount",  # not parseable
        "damage_currency": None,
        "location_text": None,
        "event_date_text": None,
        "summary": "stub",
        "evidence_spans": [],
        "confidence": 0.9,
    }
    nvs = normalize_event_numbers(ev, "disaster", "Body text.")
    assert len(nvs) == 1
    nv = nvs[0]
    assert nv.value == 0.0
    assert nv.located is False
    assert nv.confidence == 0.0


def test_normalize_crop_report_uses_yield_unit_when_present() -> None:
    ev = {
        "article_id": "c1",
        "event_type": "crop_report",
        "crop_name": "Aman paddy",
        "area_hectares": 136945,
        "yield_value": 1.5,
        "yield_unit": "tonnes per hectare",
        "season": "Aman",
        "production_year": 2024,
        "location_text": None,
        "event_date_text": None,
        "summary": "stub",
        "evidence_spans": [],
        "confidence": 0.9,
    }
    nvs = normalize_event_numbers(ev, "crop_report", "yield 1.5 tonnes; area 136,945 hectares; year 2024.")
    by_field = {nv.field_name: nv for nv in nvs}
    assert by_field["yield_value"].unit == "tonnes per hectare"  # from yield_unit
    assert by_field["yield_value"].value == 1.5
    assert by_field["yield_value"].located is True
    assert by_field["area_hectares"].unit == "hectares"
    assert by_field["area_hectares"].located is True
    assert by_field["production_year"].value == 2024


# --------------------------------------------------------------------------- #
# normalize_events_for_batch — DataFrame round trip + report
# --------------------------------------------------------------------------- #


def _articles_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"article_id": "a1", "title": "t1", "body": "Three were killed and 7 injured in the crash."},
        {"article_id": "d1", "title": "t2", "body": "Damage estimated at Tk 50 crore."},
    ])


def _ev_row(aid: str, et: str, ev: dict) -> dict:
    return {"article_id": aid, "event_index": 0, "event_type": et, "event": ev}


def test_batch_emits_per_field_report() -> None:
    events = pd.DataFrame([
        _ev_row("a1", "accident", _accident_event(death_count=3, injury_count=7)),
        _ev_row("d1", "disaster", {
            "article_id":"d1","event_type":"disaster","disaster_subtype":"cyclone",
            "affected_count": None, "death_count": None, "injury_count": None, "displaced_count": None,
            "damage_amount_text":"Tk 50 crore","damage_currency":"BDT",
            "location_text":None,"event_date_text":None,
            "summary":"x","evidence_spans":[],"confidence":0.9,
        }),
    ])
    out, report = normalize_events_for_batch(events, _articles_fixture())

    assert len(out) == 2
    assert {"numeric_values", "numeric_values_located_count"} <= set(out.columns)
    assert report.input_events == 2
    assert report.emitted_numeric_values == 3   # 2 counts + 1 amount
    assert report.located_in_body == 2          # "7" + "50" (the "3" word-form isn't located)
    assert report.free_text_amounts_parsed == 1
    assert report.free_text_amounts_failed == 0
    assert report.per_field_emitted["death_count"] == 1
    assert report.per_field_emitted["damage_amount_text"] == 1


def test_batch_raises_on_missing_columns() -> None:
    bad = pd.DataFrame({"foo": [1]})
    with pytest.raises(ValueError, match="missing required columns"):
        normalize_events_for_batch(bad, _articles_fixture())


def test_write_normalized_parquet_round_trip(tmp_path: Path) -> None:
    events = pd.DataFrame([_ev_row("a1", "accident", _accident_event(death_count=3))])
    out, _ = normalize_events_for_batch(events, _articles_fixture())
    p = tmp_path / "10_normalized.parquet"
    write_normalized_parquet(out, p)
    back = pd.read_parquet(p)
    assert back.shape == out.shape
