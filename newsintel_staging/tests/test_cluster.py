"""Tests for ``newsintel_staging.pipeline.cluster``."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.cluster import (
    cluster_events_into_incidents,
    write_incident_parquets,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _utc(y, mo, d) -> datetime:
    return datetime(y, mo, d, 12, 0, tzinfo=timezone.utc)


def _accident_ev(
    *, article_id: str = "a1", event_index: int = 0,
    subtype: str = "road", location_gid: int | None = 1336135,
    death: int | None = None, injury: int | None = None,
    summary: str = "stub",
) -> dict:
    return {
        "article_id": article_id,
        "event_index": event_index,
        "event_type": "accident",
        "event": {
            "article_id": article_id,
            "event_type": "accident",
            "accident_subtype": subtype,
            "death_count": death,
            "injury_count": injury,
            "missing_count": None,
            "vehicles_involved": [],
            "location_text": "x",
            "event_date_text": None,
            "summary": summary,
            "evidence_spans": [],
            "confidence": 0.9,
        },
        "location_mention": (
            {"raw_text": "x", "geonames_id": location_gid, "matched_name": "Tangail",
             "feature_code": "ADM2", "country": "BD", "division": "Dhaka",
             "district": "Tangail", "upazila": None,
             "latitude": 24.25, "longitude": 89.92,
             "match_score": 1.0, "unresolved_reason": None}
            if location_gid is not None else None
        ),
    }


def _crime_ev(*, article_id: str, event_index: int, subtype: str = "robbery",
              location_gid: int | None = 1336135, victim: int | None = None,
              summary: str = "stub robbery") -> dict:
    return {
        "article_id": article_id,
        "event_index": event_index,
        "event_type": "crime",
        "event": {
            "article_id": article_id, "event_type": "crime",
            "crime_subtype": subtype,
            "victim_count": victim, "suspect_count": None, "arrested_count": None,
            "weapons": [], "location_text": "x", "event_date_text": None,
            "summary": summary, "evidence_spans": [], "confidence": 0.95,
        },
        "location_mention": (
            {"raw_text": "x", "geonames_id": location_gid, "matched_name": "Tangail",
             "feature_code": "ADM2", "country": "BD", "division": "Dhaka",
             "district": "Tangail", "upazila": None,
             "latitude": 24.25, "longitude": 89.92,
             "match_score": 1.0, "unresolved_reason": None}
            if location_gid is not None else None
        ),
    }


def _events_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _articles_df(article_dates: dict[str, datetime]) -> pd.DataFrame:
    return pd.DataFrame([
        {"article_id": aid, "title": f"t-{aid}", "body": "b", "published_at": ts}
        for aid, ts in article_dates.items()
    ])


# --------------------------------------------------------------------------- #
# Empty / shape tests
# --------------------------------------------------------------------------- #


def test_empty_input_returns_empty_outputs() -> None:
    events = pd.DataFrame(columns=["article_id", "event_index", "event_type", "event", "location_mention"])
    articles = _articles_df({})
    incidents, history, report = cluster_events_into_incidents(events, articles)
    assert incidents == {}
    assert history.empty
    assert report.incidents_emitted == 0


def test_raises_on_missing_required_columns() -> None:
    bad = pd.DataFrame({"foo": [1]})
    with pytest.raises(ValueError, match="missing required columns"):
        cluster_events_into_incidents(bad, _articles_df({}))


# --------------------------------------------------------------------------- #
# Cluster key behavior
# --------------------------------------------------------------------------- #


def test_two_events_same_key_collapse_into_one_incident() -> None:
    # Same type, same subtype, same location, same publication date.
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, subtype="road"),
        _accident_ev(article_id="a2", event_index=0, subtype="road"),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 1)})

    incidents, _, report = cluster_events_into_incidents(events, arts)

    assert "accident" in incidents
    accident_df = incidents["accident"]
    assert len(accident_df) == 1                           # one cluster
    row = accident_df.iloc[0]
    assert row["member_count"] == 2
    assert {m["article_id"] for m in row["members"]} == {"a1", "a2"}
    assert report.multi_member_incidents == 1


def test_different_location_creates_separate_incidents() -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, location_gid=1336135),  # Tangail
        _accident_ev(article_id="a2", event_index=0, location_gid=9999999),  # different
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 1)})

    incidents, _, report = cluster_events_into_incidents(events, arts)
    assert len(incidents["accident"]) == 2
    assert report.multi_member_incidents == 0


def test_different_subtype_creates_separate_incidents() -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, subtype="road"),
        _accident_ev(article_id="a2", event_index=0, subtype="rail"),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 1)})

    incidents, _, _ = cluster_events_into_incidents(events, arts)
    assert len(incidents["accident"]) == 2


def test_different_publication_day_creates_separate_incidents() -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0),
        _accident_ev(article_id="a2", event_index=0),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 2)})

    incidents, _, _ = cluster_events_into_incidents(events, arts)
    assert len(incidents["accident"]) == 2


def test_same_article_different_event_indices_can_cluster_together() -> None:
    # 6 robbery events from the same article (the Highway Police listicle pattern),
    # all at different locations → 6 separate incidents (the listicle behavior).
    events = _events_df([
        _crime_ev(article_id="big", event_index=i, location_gid=1000 + i)
        for i in range(6)
    ])
    arts = _articles_df({"big": _utc(2024, 3, 1)})
    incidents, _, report = cluster_events_into_incidents(events, arts)
    assert len(incidents["crime"]) == 6
    # No multi-member incidents from a single-article listicle when locations differ.
    assert report.multi_member_incidents == 0


def test_unresolved_location_clusters_together_only_if_other_keys_match() -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, location_gid=None),
        _accident_ev(article_id="a2", event_index=0, location_gid=None),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 1)})
    incidents, _, report = cluster_events_into_incidents(events, arts)
    # Both go to "loc_unresolved" bucket — same key → 1 incident.
    assert len(incidents["accident"]) == 1
    assert report.events_with_unresolved_location == 2


# --------------------------------------------------------------------------- #
# Per-event-type handling
# --------------------------------------------------------------------------- #


def test_mixed_event_types_produce_separate_per_type_outputs() -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0),
        _crime_ev(article_id="c1", event_index=0),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "c1": _utc(2024, 7, 1)})

    incidents, _, report = cluster_events_into_incidents(events, arts)
    assert set(incidents.keys()) == {"accident", "crime"}
    assert len(incidents["accident"]) == 1
    assert len(incidents["crime"]) == 1
    assert report.incidents_by_type == {"accident": 1, "crime": 1}


# --------------------------------------------------------------------------- #
# Incident-level fields
# --------------------------------------------------------------------------- #


def test_canonical_date_is_earliest_member_published_date() -> None:
    events = _events_df([
        _accident_ev(article_id="late",  event_index=0),
        _accident_ev(article_id="early", event_index=0),
    ])
    arts = _articles_df({"late": _utc(2024, 7, 3), "early": _utc(2024, 7, 3)})
    # Both same day → same cluster. canonical_date == that day.
    incidents, _, _ = cluster_events_into_incidents(events, arts)
    row = incidents["accident"].iloc[0]
    from datetime import date
    assert row["canonical_date"] == date(2024, 7, 3)


def test_longest_member_summary_becomes_incident_summary() -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, summary="short"),
        _accident_ev(article_id="a2", event_index=0, summary="a much longer summary text"),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 1)})
    incidents, _, _ = cluster_events_into_incidents(events, arts)
    assert incidents["accident"].iloc[0]["summary"] == "a much longer summary text"


def test_canonical_location_picks_highest_match_score() -> None:
    # One member has a high match score, another low.
    ev_high = _accident_ev(article_id="a1", event_index=0, location_gid=1336135)
    ev_low = _accident_ev(article_id="a2", event_index=0, location_gid=1336135)
    ev_low["location_mention"]["match_score"] = 0.6
    events = _events_df([ev_high, ev_low])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "a2": _utc(2024, 7, 1)})
    incidents, _, _ = cluster_events_into_incidents(events, arts)
    row = incidents["accident"].iloc[0]
    assert row["canonical_location"]["match_score"] == 1.0  # picked the high-score one


# --------------------------------------------------------------------------- #
# Number history
# --------------------------------------------------------------------------- #


def test_number_history_emits_one_row_per_populated_metric_per_member() -> None:
    # Two articles report the SAME accident with different death counts.
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, death=3, injury=7),
        _accident_ev(article_id="a2", event_index=0, death=5),   # only death updated later
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1, ), "a2": _utc(2024, 7, 1)})

    _, history, report = cluster_events_into_incidents(events, arts)
    # 3 rows: (a1, death=3), (a1, injury=7), (a2, death=5)
    assert len(history) == 3
    assert report.number_history_rows == 3
    assert set(history["metric_name"]) == {"death_count", "injury_count"}
    assert set(history["article_id"]) == {"a1", "a2"}
    death_rows = history[history["metric_name"] == "death_count"]
    assert sorted(death_rows["value"]) == [3.0, 5.0]


def test_number_history_skips_null_metrics() -> None:
    events = _events_df([_accident_ev(article_id="a1", event_index=0)])  # all counts None
    arts = _articles_df({"a1": _utc(2024, 7, 1)})
    _, history, _ = cluster_events_into_incidents(events, arts)
    assert history.empty


# --------------------------------------------------------------------------- #
# Round-trip + path writer
# --------------------------------------------------------------------------- #


def test_write_incident_parquets_round_trip(tmp_path: Path) -> None:
    events = _events_df([
        _accident_ev(article_id="a1", event_index=0, death=3),
        _crime_ev(article_id="c1", event_index=0, victim=2),
    ])
    arts = _articles_df({"a1": _utc(2024, 7, 1), "c1": _utc(2024, 7, 1)})

    incidents, history, _ = cluster_events_into_incidents(events, arts)
    path_map = {
        "accident":    tmp_path / "11_accident.parquet",
        "disaster":    tmp_path / "11_disaster.parquet",
        "crop_report": tmp_path / "11_crop_report.parquet",
        "crime":       tmp_path / "11_crime.parquet",
    }
    history_path = tmp_path / "11_number_history.parquet"
    write_incident_parquets(incidents, history, path_map=path_map, history_path=history_path)

    assert path_map["accident"].exists()
    assert path_map["crime"].exists()
    # disaster + crop_report had no events → no parquet written for them.
    assert not path_map["disaster"].exists()
    assert not path_map["crop_report"].exists()
    assert history_path.exists()

    back_acc = pd.read_parquet(path_map["accident"])
    assert len(back_acc) == 1
    back_hist = pd.read_parquet(history_path)
    assert len(back_hist) == 2  # death + victim
