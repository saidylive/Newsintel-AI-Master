"""Tests for ``newsintel_staging.pipeline.promotion``."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.promotion import (
    build_promotion_payload,
    write_promotion_parquet,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _utc(y, mo, d) -> datetime:
    return datetime(y, mo, d, 12, 0, tzinfo=timezone.utc)


def _incident_row(
    *,
    incident_id: str,
    event_type: str,
    subtype: str | None,
    members: list[dict],
    canonical_location: dict | None = None,
    summary: str = "an incident",
) -> dict:
    """Row shaped like one from s11_incidents_<type>.parquet."""
    pub_dates = [m["published_at"] for m in members if m.get("published_at")]
    return {
        "incident_id": incident_id,
        "event_type": event_type,
        "subtype": subtype,
        "canonical_location": canonical_location,
        "canonical_date": min(pub_dates).date() if pub_dates else None,
        "earliest_published_at": min(pub_dates) if pub_dates else None,
        "latest_published_at": max(pub_dates) if pub_dates else None,
        "member_count": len(members),
        "summary": summary,
        "members": members,
    }


def _member(*, article_id: str, event_index: int = 0, summary: str = "stub",
            published_at: datetime | None = None, confidence: float = 0.9) -> dict:
    return {
        "article_id": article_id, "event_index": event_index,
        "event_type": "accident", "published_at": published_at,
        "summary": summary, "location_text": None, "event_date_text": None,
        "confidence": confidence,
    }


def _bd_location() -> dict:
    return {
        "raw_text": "Tangail", "geonames_id": 1336135,
        "matched_name": "Tangail", "feature_code": "ADM2", "country": "BD",
        "division": "Dhaka Division", "district": "Tangail", "upazila": None,
        "latitude": 24.25, "longitude": 89.92,
        "match_score": 1.0, "unresolved_reason": None,
    }


def _normalized_events_df() -> pd.DataFrame:
    """Two events: one accident (a1), one crime (c1)."""
    return pd.DataFrame([
        {
            "article_id": "a1", "event_index": 0, "event_type": "accident",
            "event": {
                "article_id": "a1", "event_type": "accident",
                "accident_subtype": "road",
                "death_count": 3, "injury_count": 7, "missing_count": None,
                "vehicles_involved": ["bus", "truck"],
                "location_text": "Tangail", "event_date_text": "yesterday",
                "summary": "stub",
                "evidence_spans": [
                    {"field": "body", "text": "Three were killed in a bus crash."},
                    {"field": "title", "text": "Bus crash kills 3"},
                ],
                "confidence": 0.95,
            },
        },
        {
            "article_id": "c1", "event_index": 0, "event_type": "crime",
            "event": {
                "article_id": "c1", "event_type": "crime",
                "crime_subtype": "robbery",
                "victim_count": None, "suspect_count": None, "arrested_count": None,
                "weapons": ["firearm"],
                "location_text": "Narsingdi", "event_date_text": "early today",
                "summary": "stub",
                "evidence_spans": [{"field": "body", "text": "Armed robbers attacked the camp."}],
                "confidence": 1.0,
            },
        },
    ])


def _number_history_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"incident_id": "inc_a", "event_type": "accident", "article_id": "a1",
         "event_index": 0, "metric_name": "death_count", "value": 3.0,
         "unit": "people", "published_at": _utc(2024, 7, 1)},
        {"incident_id": "inc_a", "event_type": "accident", "article_id": "a1",
         "event_index": 0, "metric_name": "injury_count", "value": 7.0,
         "unit": "people", "published_at": _utc(2024, 7, 1)},
    ])


def _articles_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"article_id": "a1", "source": "thedailystar"},
        {"article_id": "c1", "source": "thefinancialexpress"},
    ])


# --------------------------------------------------------------------------- #
# Empty path
# --------------------------------------------------------------------------- #


def test_empty_input_returns_empty_output() -> None:
    out, report = build_promotion_payload({})
    assert out.empty
    # Schema columns should still be present
    from newsintel_staging.schemas.promotion import PromotionRecord
    assert set(out.columns) == set(PromotionRecord.model_fields.keys())
    assert report.input_incidents == 0
    assert report.output_records == 0


def test_empty_per_type_df_skipped() -> None:
    out, report = build_promotion_payload({
        "accident": pd.DataFrame(),
        "crime": pd.DataFrame(),
    })
    assert out.empty
    assert report.incidents_by_type == {}


# --------------------------------------------------------------------------- #
# Happy paths
# --------------------------------------------------------------------------- #


def test_single_incident_with_one_member() -> None:
    incidents = {
        "accident": pd.DataFrame([_incident_row(
            incident_id="inc_a", event_type="accident", subtype="road",
            members=[_member(article_id="a1", published_at=_utc(2024, 7, 1))],
            canonical_location=_bd_location(),
            summary="A bus crashed on the highway.",
        )]),
    }
    out, report = build_promotion_payload(
        incidents,
        normalized_events_df=_normalized_events_df(),
        number_history_df=_number_history_df(),
        articles_df=_articles_df(),
        extraction_model="qwen2.5:7b-instruct",
    )

    assert len(out) == 1
    row = out.iloc[0]
    assert row["incident_id"] == "inc_a"
    assert row["event_type"] == "accident"
    assert row["subtype"] == "road"
    # Location flattened
    assert row["country"] == "BD"
    assert row["district"] == "Tangail"
    assert row["latitude"] == 24.25
    assert row["geonames_id"] == 1336135
    # Members
    assert row["member_count"] == 1
    assert len(row["members"]) == 1
    assert row["members"][0]["article_id"] == "a1"
    assert row["members"][0]["source"] == "thedailystar"
    # Publishers + model
    assert row["source_publishers"] == ["thedailystar"]
    assert row["extraction_model"] == "qwen2.5:7b-instruct"
    # Evidence (2 spans on accident event)
    assert len(row["evidence"]) == 2
    assert {e["field"] for e in row["evidence"]} == {"body", "title"}
    # Entities (vehicles_involved → entity_type='vehicle')
    assert len(row["entities"]) == 2
    assert {e["entity_name"] for e in row["entities"]} == {"bus", "truck"}
    assert all(e["entity_type"] == "vehicle" for e in row["entities"])
    # Numeric values (2 rows in history)
    assert len(row["numeric_values"]) == 2
    assert {n["metric_name"] for n in row["numeric_values"]} == {"death_count", "injury_count"}
    # Report rollup
    assert report.output_records == 1
    assert report.evidence_total == 2
    assert report.entities_total == 2
    assert report.numeric_values_total == 2
    assert report.source_publishers_distinct == 1


def test_crime_extracts_weapons_as_entities() -> None:
    incidents = {
        "crime": pd.DataFrame([_incident_row(
            incident_id="inc_c", event_type="crime", subtype="robbery",
            members=[_member(article_id="c1", published_at=_utc(2024, 3, 5))],
        )]),
    }
    out, _ = build_promotion_payload(
        incidents,
        normalized_events_df=_normalized_events_df(),
        articles_df=_articles_df(),
    )
    row = out.iloc[0]
    assert len(row["entities"]) == 1
    assert row["entities"][0]["entity_type"] == "weapon"
    assert row["entities"][0]["entity_name"] == "firearm"


def test_nested_event_arrays_do_not_require_boolean_truth_value() -> None:
    events = _normalized_events_df()
    ev = dict(events.loc[0, "event"])
    ev["evidence_spans"] = pd.array(ev["evidence_spans"], dtype="object")
    ev["vehicles_involved"] = pd.array(ev["vehicles_involved"], dtype="object")
    events.at[0, "event"] = ev
    incidents = {
        "accident": pd.DataFrame([_incident_row(
            incident_id="inc_array", event_type="accident", subtype="road",
            members=[_member(article_id="a1", published_at=_utc(2024, 7, 1))],
        )]),
    }

    out, report = build_promotion_payload(
        incidents,
        normalized_events_df=events,
        articles_df=_articles_df(),
    )

    row = out.iloc[0]
    assert len(row["evidence"]) == 2
    assert {e["entity_name"] for e in row["entities"]} == {"bus", "truck"}
    assert report.evidence_total == 2
    assert report.entities_total == 2


def test_multi_member_incident_aggregates_evidence_across_members() -> None:
    # Two members reporting same incident — evidence comes from both.
    incidents = {
        "accident": pd.DataFrame([_incident_row(
            incident_id="inc_a2", event_type="accident", subtype="road",
            members=[
                _member(article_id="a1", published_at=_utc(2024, 7, 1)),
                _member(article_id="c1", published_at=_utc(2024, 7, 1)),  # reuse c1 as 2nd member
            ],
            canonical_location=_bd_location(),
        )]),
    }
    out, report = build_promotion_payload(
        incidents,
        normalized_events_df=_normalized_events_df(),
        articles_df=_articles_df(),
    )
    row = out.iloc[0]
    assert row["member_count"] == 2
    # Combined evidence: 2 spans from a1 (accident) + 1 from c1 (crime) = 3
    assert len(row["evidence"]) == 3
    # Combined publishers — sorted set
    assert row["source_publishers"] == ["thedailystar", "thefinancialexpress"]
    assert report.evidence_total == 3
    assert report.source_publishers_distinct == 2


def test_top_confidence_is_member_max() -> None:
    incidents = {
        "accident": pd.DataFrame([_incident_row(
            incident_id="inc_a3", event_type="accident", subtype="road",
            members=[
                _member(article_id="a1", confidence=0.7, published_at=_utc(2024, 7, 1)),
                _member(article_id="a1", event_index=99, confidence=0.95, published_at=_utc(2024, 7, 2)),
            ],
        )]),
    }
    out, _ = build_promotion_payload(incidents)
    assert out.iloc[0]["top_confidence"] == 0.95


def test_member_without_event_join_is_counted() -> None:
    # Member references event (a1, 0) but no normalized_events row matches.
    incidents = {
        "accident": pd.DataFrame([_incident_row(
            incident_id="inc_orphan", event_type="accident", subtype="road",
            members=[_member(article_id="ghost", published_at=_utc(2024, 7, 1))],
        )]),
    }
    out, report = build_promotion_payload(
        incidents,
        normalized_events_df=_normalized_events_df(),  # has a1+c1, NOT ghost
        articles_df=_articles_df(),
    )
    row = out.iloc[0]
    assert row["evidence"] == []
    assert row["entities"] == []
    assert report.members_without_event_join == 1


# --------------------------------------------------------------------------- #
# Report counts roll up correctly
# --------------------------------------------------------------------------- #


def test_report_counts_match_records() -> None:
    incidents = {
        "accident": pd.DataFrame([
            _incident_row(incident_id=f"inc_a{i}", event_type="accident",
                          subtype="road",
                          members=[_member(article_id="a1", published_at=_utc(2024, 7, 1))],
                          canonical_location=_bd_location())
            for i in range(3)
        ]),
        "crime": pd.DataFrame([
            _incident_row(incident_id=f"inc_c{i}", event_type="crime",
                          subtype="robbery",
                          members=[_member(article_id="c1", published_at=_utc(2024, 3, 5))])
            for i in range(2)
        ]),
    }
    out, report = build_promotion_payload(
        incidents,
        normalized_events_df=_normalized_events_df(),
        articles_df=_articles_df(),
    )
    assert len(out) == 5
    assert report.input_incidents == 5
    assert report.output_records == 5
    assert report.incidents_by_type == {"accident": 3, "crime": 2}
    assert report.members_total == 5
    # Each accident → 2 evidence + 2 entities, each crime → 1 evidence + 1 entity
    assert report.evidence_total == 3 * 2 + 2 * 1
    assert report.entities_total == 3 * 2 + 2 * 1


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_write_promotion_parquet_round_trip(tmp_path: Path) -> None:
    incidents = {
        "accident": pd.DataFrame([_incident_row(
            incident_id="inc_x", event_type="accident", subtype="road",
            members=[_member(article_id="a1", published_at=_utc(2024, 7, 1))],
            canonical_location=_bd_location(),
        )]),
    }
    out, _ = build_promotion_payload(
        incidents,
        normalized_events_df=_normalized_events_df(),
        articles_df=_articles_df(),
    )
    p = tmp_path / "subdir" / "13_promotion_payload.parquet"
    write_promotion_parquet(out, p)
    back = pd.read_parquet(p)
    assert back.shape == out.shape
    assert back.iloc[0]["incident_id"] == "inc_x"


def test_all_event_types_supported() -> None:
    """Sanity: pipeline supports all 4 event_types (no KeyError on subtype lookup)."""
    incidents = {
        et: pd.DataFrame([_incident_row(
            incident_id=f"inc_{et}", event_type=et, subtype=None,
            members=[_member(article_id="a1", published_at=_utc(2024, 7, 1))],
        )])
        for et in ("accident", "disaster", "crop_report", "crime")
    }
    out, report = build_promotion_payload(incidents)
    assert len(out) == 4
    assert set(out["event_type"]) == {"accident", "disaster", "crop_report", "crime"}
    assert report.incidents_by_type == {"accident": 1, "disaster": 1, "crop_report": 1, "crime": 1}
