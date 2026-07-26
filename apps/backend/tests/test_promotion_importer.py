"""Tests for the promotion-payload → Postgres importer."""
from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import func, select

from app.models import EventEntity, EventEvidence, NewsEvent
from app.services.importers.promotion_importer import PromotionImportService


def _row(incident_id: str, **overrides) -> dict:
    row = {
        "incident_id": incident_id,
        "event_type": "accident",
        "subtype": "road",
        "canonical_date": "2023-05-01",
        "earliest_published_at": "2023-05-01T09:00:00",
        "latest_published_at": "2023-05-02T09:00:00",
        "country": "BD",
        "division": "Dhaka",
        "district": "Gazipur",
        "upazila": "Kaliakair",
        "location_text": "Dhaka-Tangail highway",
        "latitude": 24.07,
        "longitude": 90.22,
        "geonames_id": 123,
        "summary": "A bus collision on the highway.",
        "member_count": 2,
        "top_confidence": 0.91,
        "extraction_model": "test-model",
        "source_publishers": ["Prothom Alo", "Daily Star"],
        "members": [{"article_id": "a1", "event_index": 0, "summary": "s", "confidence": 0.9}],
        "evidence": [
            {"article_id": "a1", "event_index": 0, "field": "body", "text": "two killed"}
        ],
        "entities": [
            {"article_id": "a1", "event_index": 0, "entity_type": "vehicle", "entity_name": "bus"},
            {"article_id": "a1", "event_index": 0, "entity_type": "vehicle", "entity_name": "truck"},
        ],
        "numeric_values": [
            # two members report deaths — importer keeps the max
            {"article_id": "a1", "event_index": 0, "metric_name": "death_count", "value": 2},
            {"article_id": "a2", "event_index": 0, "metric_name": "death_count", "value": 3},
            {"article_id": "a1", "event_index": 0, "metric_name": "arrested_count", "value": 1},
            # unmapped metric — kept in JSONB, ignored for scalar columns
            {"article_id": "a1", "event_index": 0, "metric_name": "area_hectares", "value": 50},
        ],
    }
    row.update(overrides)
    return row


def _write_parquet(tmp_path, rows: list[dict]):
    path = tmp_path / "13_promotion_payload.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_import_maps_incident_to_news_event(db_session, tmp_path):
    path = _write_parquet(tmp_path, [_row("inc_1")])
    result = PromotionImportService(db_session).import_payload(source=path)

    assert result.inserted == 1
    assert result.updated == 0
    assert result.entities == 2
    assert result.evidence == 1

    event = db_session.scalar(select(NewsEvent).where(NewsEvent.incident_id == "inc_1"))
    assert event is not None
    assert event.event_type == "accident"
    assert event.event_subtype == "road"
    assert event.district == "Gazipur"
    assert event.member_count == 2
    assert float(event.confidence) == pytest.approx(0.91)
    assert event.article_id is None
    # max across members
    assert event.death_count == 3
    assert event.arrest_count == 1
    # derived from entity count
    assert event.vehicle_count == 2
    # lossless metrics kept, including the unmapped one
    metric_names = {m["metric_name"] for m in event.metrics}
    assert "area_hectares" in metric_names
    assert event.source_publishers == ["Prothom Alo", "Daily Star"]


def test_reimport_is_idempotent(db_session, tmp_path):
    path = _write_parquet(tmp_path, [_row("inc_1"), _row("inc_2")])
    PromotionImportService(db_session).import_payload(source=path)

    # Re-run with an updated summary for inc_1
    path2 = _write_parquet(
        tmp_path, [_row("inc_1", summary="Updated summary."), _row("inc_2")]
    )
    result = PromotionImportService(db_session).import_payload(source=path2)

    assert result.inserted == 0
    assert result.updated == 2
    # no duplicate rows or orphaned children
    assert db_session.scalar(select(func.count()).select_from(NewsEvent)) == 2
    assert db_session.scalar(select(func.count()).select_from(EventEntity)) == 4
    assert db_session.scalar(select(func.count()).select_from(EventEvidence)) == 2
    updated = db_session.scalar(select(NewsEvent).where(NewsEvent.incident_id == "inc_1"))
    assert updated.summary == "Updated summary."


def test_missing_source_raises(db_session, tmp_path):
    with pytest.raises(FileNotFoundError):
        PromotionImportService(db_session).import_payload(source=tmp_path / "nope.parquet")


def test_blank_incident_id_is_skipped(db_session, tmp_path):
    path = _write_parquet(tmp_path, [_row("inc_1"), _row("")])
    result = PromotionImportService(db_session).import_payload(source=path)
    assert result.inserted == 1
    assert result.skipped == 1
