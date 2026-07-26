"""Load the teacher pipeline's promotion payload into Postgres.

``13_promotion_payload.parquet`` is the staging pipeline's final deliverable:
one row per clustered incident (see
``newsintel_staging/schemas/promotion.py::PromotionRecord``). This importer maps
each incident to one ``news_events`` row keyed by a unique ``incident_id``, with:

- ``numeric_values``  → the scalar count columns (max per metric) + a lossless
  ``metrics`` JSONB copy
- ``entities``        → ``event_entities`` rows
- ``evidence``        → ``event_evidence`` rows
- ``members`` / ``source_publishers`` → JSONB provenance columns

It is idempotent: re-importing an ``incident_id`` updates the row in place and
replaces its child rows, so a re-run (or a re-cluster) never duplicates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.paths import STAGING_DIR
from app.models import EventEntity, EventEvidence, NewsEvent

DEFAULT_PAYLOAD = STAGING_DIR / "13_promotion_payload.parquet"

# numeric_values.metric_name → news_events scalar column. Metrics without a
# column (displaced_count, missing_count, area_hectares, production_year,
# yield_value) are kept losslessly in the ``metrics`` JSONB but not aggregated.
_METRIC_TO_COLUMN = {
    "death_count": "death_count",
    "injury_count": "injury_count",
    "arrested_count": "arrest_count",
    "affected_count": "affected_count",
    "victim_count": "victim_count",
    "suspect_count": "suspect_count",
}


@dataclass(frozen=True)
class PromotionImportResult:
    total_rows: int
    inserted: int
    updated: int
    skipped: int
    entities: int
    evidence: int


def _listify(value: Any) -> list[Any]:
    """pandas hands back numpy arrays for list columns; normalise to a list."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value) if value is not None else []


def _clean(value: Any) -> Any:
    """JSON-safe python scalar (numpy/NaN/Timestamp → str/None/native)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return value


def _clean_mapping(row: Any) -> dict[str, Any]:
    return {str(k): _clean(v) for k, v in dict(row).items()}


def _to_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        return Decimal(str(value))
    except (TypeError, ValueError):
        return None


def _to_date(value: Any) -> date | None:
    if value is None or value == "" or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    ts = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(ts) else ts.date()


class PromotionImportService:
    def __init__(self, db: Session):
        self.db = db

    def import_payload(
        self, source: str | Path | None = None, batch_size: int = 500
    ) -> PromotionImportResult:
        path = Path(source) if source else DEFAULT_PAYLOAD
        if not path.exists():
            raise FileNotFoundError(f"Promotion payload not found: {path}")

        df = pd.read_parquet(path)
        inserted = updated = skipped = ent_count = ev_count = 0

        for position, (_, row) in enumerate(df.iterrows(), start=1):
            incident_id = _clean(row.get("incident_id"))
            if not incident_id:
                skipped += 1
                continue

            event = self.db.scalar(
                select(NewsEvent).where(NewsEvent.incident_id == incident_id)
            )
            is_new = event is None
            if is_new:
                event = NewsEvent(incident_id=incident_id)
                self.db.add(event)
            else:
                # Idempotent replace: drop children before re-inserting.
                self.db.execute(delete(EventEntity).where(EventEntity.event_id == event.id))
                self.db.execute(delete(EventEvidence).where(EventEvidence.event_id == event.id))

            entities = [_clean_mapping(e) for e in _listify(row.get("entities"))]
            numeric = [_clean_mapping(n) for n in _listify(row.get("numeric_values"))]
            members = [_clean_mapping(m) for m in _listify(row.get("members"))]
            evidence = [_clean_mapping(v) for v in _listify(row.get("evidence"))]

            self._apply_scalars(event, row, entities, numeric, members)
            self.db.flush()  # assign event.id for children

            for e in entities:
                self.db.add(
                    EventEntity(
                        event_id=event.id,
                        entity_type=str(e.get("entity_type") or "unknown"),
                        entity_name=str(e.get("entity_name") or ""),
                    )
                )
                ent_count += 1
            for v in evidence:
                self.db.add(
                    EventEvidence(
                        event_id=event.id,
                        field_name=v.get("field"),
                        evidence_sentence=v.get("text"),
                    )
                )
                ev_count += 1

            inserted += int(is_new)
            updated += int(not is_new)
            if position % batch_size == 0:
                self.db.flush()

        self.db.commit()
        return PromotionImportResult(
            total_rows=len(df),
            inserted=inserted,
            updated=updated,
            skipped=skipped,
            entities=ent_count,
            evidence=ev_count,
        )

    def _apply_scalars(
        self,
        event: NewsEvent,
        row: Any,
        entities: list[dict[str, Any]],
        numeric: list[dict[str, Any]],
        members: list[dict[str, Any]],
    ) -> None:
        event.event_type = str(row.get("event_type"))
        event.event_subtype = _clean(row.get("subtype"))
        event.event_date = _to_date(row.get("canonical_date"))
        event.country = _clean(row.get("country"))
        event.division = _clean(row.get("division"))
        event.district = _clean(row.get("district"))
        event.upazila = _clean(row.get("upazila"))
        event.location_text = _clean(row.get("location_text"))
        event.latitude = _to_decimal(row.get("latitude"))
        event.longitude = _to_decimal(row.get("longitude"))
        event.geonames_id = _to_int(row.get("geonames_id"))
        event.summary = _clean(row.get("summary"))
        event.confidence = _to_decimal(row.get("top_confidence"))
        event.extraction_model = _clean(row.get("extraction_model"))
        event.member_count = _to_int(row.get("member_count"))
        event.source_publishers = [str(p) for p in _listify(row.get("source_publishers"))]
        event.members = members
        event.metrics = numeric
        event.article_id = None

        # Count columns: max value reported across members for each mapped metric.
        maxima: dict[str, int] = {}
        for nv in numeric:
            column = _METRIC_TO_COLUMN.get(str(nv.get("metric_name")))
            if column is None:
                continue
            val = _to_int(nv.get("value"))
            if val is None:
                continue
            maxima[column] = max(maxima.get(column, val), val)
        for column in _METRIC_TO_COLUMN.values():
            setattr(event, column, maxima.get(column))

        vehicles = sum(1 for e in entities if str(e.get("entity_type")) == "vehicle")
        event.vehicle_count = vehicles or None
