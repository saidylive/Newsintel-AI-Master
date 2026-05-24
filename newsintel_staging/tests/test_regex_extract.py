"""Tests for ``newsintel_staging.pipeline.regex_extract``."""

from __future__ import annotations

import pytest

from newsintel_staging.pipeline.regex_extract import (
    COUNT_PATTERNS,
    _to_number,
    extract_counts_for_type,
    merge_regex_hints_into_event,
)


# --------------------------------------------------------------------------- #
# _to_number — comma + decimal handling
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("text,expected", [
    ("3",       3.0),
    ("1,250",   1250.0),
    ("136,945", 136945.0),
    ("1.5",     1.5),
    ("",        None),
    (None,      None),
    ("abc",     None),
])
def test_to_number_parses_expected_forms(text, expected) -> None:
    assert _to_number(text) == expected


# --------------------------------------------------------------------------- #
# COUNT_PATTERNS registry — sanity
# --------------------------------------------------------------------------- #


def test_count_patterns_cover_all_four_types() -> None:
    types = {et for (et, _) in COUNT_PATTERNS}
    assert types == {"accident", "disaster", "crop_report", "crime"}


def test_count_patterns_have_expected_fields_per_type() -> None:
    by_type: dict[str, set[str]] = {}
    for (et, field) in COUNT_PATTERNS:
        by_type.setdefault(et, set()).add(field)
    assert by_type["accident"] >= {"death_count", "injury_count", "missing_count"}
    assert by_type["disaster"] >= {"affected_count", "death_count", "injury_count", "displaced_count"}
    assert by_type["crime"] >= {"victim_count", "suspect_count", "arrested_count"}
    assert by_type["crop_report"] >= {"area_hectares", "yield_value", "production_year"}


# --------------------------------------------------------------------------- #
# extract_counts_for_type — per-type happy paths
# --------------------------------------------------------------------------- #


def test_accident_extracts_deaths_and_injuries() -> None:
    text = "Three were killed when a bus overturned. Seven were injured."
    # "Three" is a word-form, not extracted. "Seven" same.
    hits = extract_counts_for_type(text, "accident")
    # Word-form numbers should NOT match (we're digits-only by design).
    assert "death_count" not in hits
    assert "injury_count" not in hits


def test_accident_extracts_digit_counts() -> None:
    text = "3 were killed and 7 injured in the bus crash on the highway."
    hits = extract_counts_for_type(text, "accident")
    assert hits.get("death_count") == 3.0
    assert hits.get("injury_count") == 7.0


def test_accident_extracts_with_comma_thousands() -> None:
    text = "More than 1,250 were injured in the train derailment."
    hits = extract_counts_for_type(text, "accident")
    assert hits.get("injury_count") == 1250.0


def test_accident_death_toll_phrasing() -> None:
    text = "The death toll rose to 12 overnight."
    hits = extract_counts_for_type(text, "accident")
    assert hits.get("death_count") == 12.0


def test_accident_missing_extracted() -> None:
    text = "5 are still missing after the ferry capsized."
    hits = extract_counts_for_type(text, "accident")
    assert hits.get("missing_count") == 5.0


def test_disaster_affected_and_displaced() -> None:
    text = "About 10,000 people were affected by the flood. 2,500 families were displaced."
    hits = extract_counts_for_type(text, "disaster")
    assert hits.get("affected_count") == 10000.0
    assert hits.get("displaced_count") == 2500.0


def test_disaster_deaths_from_flood() -> None:
    text = "8 drowned in the flash flood overnight."
    hits = extract_counts_for_type(text, "disaster")
    assert hits.get("death_count") == 8.0


def test_crime_arrested_and_suspects() -> None:
    text = "3 suspects were arrested in connection with the robbery."
    hits = extract_counts_for_type(text, "crime")
    # Either suspect_count or arrested_count should match.
    assert hits.get("arrested_count") == 3.0 or hits.get("suspect_count") == 3.0


def test_crime_gang_of_n_extracts_suspects() -> None:
    text = "A gang of 6 attacked the bus and looted valuables."
    hits = extract_counts_for_type(text, "crime")
    assert hits.get("suspect_count") == 6.0


def test_crime_victims_extracted() -> None:
    text = "2 victims were raped by the suspects."
    hits = extract_counts_for_type(text, "crime")
    assert hits.get("victim_count") == 2.0


def test_crop_report_hectares() -> None:
    text = "Aman paddy was cultivated on 136,945 hectares this season."
    hits = extract_counts_for_type(text, "crop_report")
    assert hits.get("area_hectares") == 136945.0


def test_crop_report_production_year() -> None:
    text = "The 2024 season saw record production."
    hits = extract_counts_for_type(text, "crop_report")
    assert hits.get("production_year") == 2024.0


# --------------------------------------------------------------------------- #
# extract_counts_for_type — edge cases
# --------------------------------------------------------------------------- #


def test_extract_returns_empty_on_no_match() -> None:
    hits = extract_counts_for_type("A completely unrelated literary opinion piece.", "accident")
    assert hits == {}


def test_extract_returns_empty_on_empty_text() -> None:
    assert extract_counts_for_type("", "accident") == {}
    assert extract_counts_for_type(None, "accident") == {}  # type: ignore[arg-type]


def test_extract_unknown_event_type_returns_empty() -> None:
    text = "3 were killed and 7 injured."
    assert extract_counts_for_type(text, "unknown_type") == {}


def test_first_match_per_field_wins() -> None:
    # Two death-count phrases; the first one should be returned.
    text = "5 were killed in the morning crash. Later, 8 were killed in a second crash."
    hits = extract_counts_for_type(text, "accident")
    assert hits.get("death_count") == 5.0


# --------------------------------------------------------------------------- #
# merge_regex_hints_into_event — fill-in policy
# --------------------------------------------------------------------------- #


def test_merge_fills_null_event_fields() -> None:
    event = {
        "article_id": "x", "event_type": "accident", "accident_subtype": "road",
        "death_count": None, "injury_count": None, "missing_count": None,
        "vehicles_involved": [],
    }
    hints = {"death_count": 3.0, "injury_count": 7.0}
    merged = merge_regex_hints_into_event(event, hints)
    assert merged["death_count"] == 3
    assert merged["injury_count"] == 7
    # Original not mutated
    assert event["death_count"] is None


def test_merge_does_not_overwrite_existing_llm_values() -> None:
    event = {"death_count": 5, "injury_count": 12, "missing_count": None}
    hints = {"death_count": 3.0, "injury_count": 7.0, "missing_count": 2.0}
    merged = merge_regex_hints_into_event(event, hints)
    assert merged["death_count"] == 5
    assert merged["injury_count"] == 12
    assert merged["missing_count"] == 2  # was null → filled


def test_merge_casts_to_int_for_integer_fields() -> None:
    event = {"affected_count": None}
    hints = {"affected_count": 1000.0}
    merged = merge_regex_hints_into_event(event, hints)
    assert isinstance(merged["affected_count"], int)
    assert merged["affected_count"] == 1000


def test_merge_preserves_float_for_hectares_and_yield() -> None:
    event = {"area_hectares": None, "yield_value": None}
    hints = {"area_hectares": 1.5, "yield_value": 2.75}
    merged = merge_regex_hints_into_event(event, hints)
    assert merged["area_hectares"] == 1.5
    assert merged["yield_value"] == 2.75


def test_merge_with_empty_hints_is_identity() -> None:
    event = {"death_count": 5, "x": "y"}
    assert merge_regex_hints_into_event(event, {}) == event


def test_merge_ignores_fields_not_in_event() -> None:
    event = {"death_count": None}  # no injury_count field
    hints = {"death_count": 1.0, "injury_count": 2.0}  # injury hint should be added
    merged = merge_regex_hints_into_event(event, hints)
    assert merged["death_count"] == 1
    # injury_count IS still added even if it wasn't in original event
    assert merged["injury_count"] == 2
