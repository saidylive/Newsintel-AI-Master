"""Stage 13 — build the promotion payload parquet.

Joins:
- ``s11_incidents_<type>.parquet`` for the incident + member skeleton
- ``s10_normalized_events.parquet`` for the per-member event dict
  (where ``evidence_spans``, ``vehicles_involved``, ``weapons``,
  ``numeric_values`` live)
- ``s11_incidents_number_history.parquet`` for per-metric values
- ``s02_cleaned_articles.parquet`` for the per-article ``source`` publisher

Emits ``s13_promotion_payload.parquet`` — one row per incident,
:class:`PromotionRecord`-shaped.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from newsintel_staging.schemas.promotion import (
    PromotionEntity,
    PromotionEvidence,
    PromotionMember,
    PromotionNumericValue,
    PromotionRecord,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Per-event-type entity-field registry
# --------------------------------------------------------------------------- #

_ENTITY_LIST_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "accident": (("vehicles_involved", "vehicle"),),
    "disaster": (),
    "crime":    (("weapons", "weapon"),),
    "crop_report": (),
}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class PromotionReport:
    input_incidents: int
    output_records: int
    incidents_by_type: dict[str, int] = field(default_factory=dict)
    members_total: int = 0
    evidence_total: int = 0
    entities_total: int = 0
    numeric_values_total: int = 0
    source_publishers_distinct: int = 0
    members_without_event_join: int = 0  # member referenced an article+index not in s10

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def build_promotion_payload(
    incidents_by_type: dict[str, pd.DataFrame],
    *,
    normalized_events_df: pd.DataFrame | None = None,
    number_history_df: pd.DataFrame | None = None,
    articles_df: pd.DataFrame | None = None,
    extraction_model: str | None = None,
) -> tuple[pd.DataFrame, PromotionReport]:
    """Flatten per-type incident parquets into one promotion-payload DataFrame."""
    # Build lookup indexes once.
    event_by_key: dict[tuple[str, int], dict] = {}
    if normalized_events_df is not None and not normalized_events_df.empty:
        for r in normalized_events_df.itertuples(index=False):
            event_by_key[(r.article_id, int(r.event_index))] = dict(r.event)

    history_by_incident: dict[str, list[dict]] = {}
    if number_history_df is not None and not number_history_df.empty:
        for r in number_history_df.itertuples(index=False):
            history_by_incident.setdefault(r.incident_id, []).append({
                "article_id": r.article_id,
                "event_index": int(r.event_index),
                "metric_name": r.metric_name,
                "value": float(r.value),
                "unit": r.unit if pd.notna(r.unit) else None,
                "published_at": r.published_at if pd.notna(r.published_at) else None,
            })

    source_by_aid: dict[str, str | None] = {}
    if articles_df is not None and not articles_df.empty:
        source_by_aid = {
            r.article_id: (r.source if pd.notna(r.source) else None)
            for r in articles_df.itertuples(index=False)
        }

    records: list[PromotionRecord] = []
    members_without_event_join = 0
    publishers_seen: set[str] = set()
    incidents_by_type_counts: dict[str, int] = {}

    for event_type, df in incidents_by_type.items():
        if df is None or df.empty:
            continue
        incidents_by_type_counts[event_type] = int(len(df))
        for inc in df.itertuples(index=False):
            rec, members_no_join = _build_record(
                inc, event_type,
                event_by_key=event_by_key,
                history_by_incident=history_by_incident,
                source_by_aid=source_by_aid,
                extraction_model=extraction_model,
            )
            members_without_event_join += members_no_join
            publishers_seen.update(rec.source_publishers)
            records.append(rec)

    out_df = (
        pd.DataFrame([r.model_dump(mode="json") for r in records])
        if records
        else pd.DataFrame(columns=list(PromotionRecord.model_fields.keys()))
    )

    report = PromotionReport(
        input_incidents=sum(incidents_by_type_counts.values()),
        output_records=len(records),
        incidents_by_type=incidents_by_type_counts,
        members_total=sum(r.member_count for r in records),
        evidence_total=sum(len(r.evidence) for r in records),
        entities_total=sum(len(r.entities) for r in records),
        numeric_values_total=sum(len(r.numeric_values) for r in records),
        source_publishers_distinct=len(publishers_seen),
        members_without_event_join=members_without_event_join,
    )
    logger.info(
        "build_promotion_payload: %d incidents → %d records "
        "(members=%d, evidence=%d, entities=%d, numerics=%d; joins missing=%d)",
        report.input_incidents, report.output_records,
        report.members_total, report.evidence_total,
        report.entities_total, report.numeric_values_total,
        report.members_without_event_join,
    )
    return out_df, report


def write_promotion_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d promotion records to %s", len(df), out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _build_record(
    inc,
    event_type: str,
    *,
    event_by_key: dict[tuple[str, int], dict],
    history_by_incident: dict[str, list[dict]],
    source_by_aid: dict[str, str | None],
    extraction_model: str | None,
) -> tuple[PromotionRecord, int]:
    """Construct one PromotionRecord. Returns (record, members_without_join_count)."""
    incident_id = inc.incident_id
    raw_members = list(inc.members) if inc.members is not None else []
    canonical_loc = dict(inc.canonical_location) if inc.canonical_location is not None and not _is_nan(inc.canonical_location) else {}

    # --- members (flat + with source) ----------------------------------- #
    members: list[PromotionMember] = []
    publishers: list[str] = []
    for m_raw in raw_members:
        if not isinstance(m_raw, dict):
            continue
        aid = m_raw.get("article_id")
        source = source_by_aid.get(aid)
        if source:
            publishers.append(source)
        members.append(PromotionMember(
            article_id=aid,
            event_index=int(m_raw.get("event_index") or 0),
            source=source,
            published_at=_to_dt(m_raw.get("published_at")),
            summary=str(m_raw.get("summary") or "(no summary)"),
            confidence=float(m_raw.get("confidence") or 0.0),
        ))

    # --- evidence + entities (require the joined event dict) ----------- #
    evidence: list[PromotionEvidence] = []
    entities: list[PromotionEntity] = []
    members_no_join = 0
    entity_specs = _ENTITY_LIST_FIELDS.get(event_type, ())

    for m in members:
        ev = event_by_key.get((m.article_id, m.event_index))
        if ev is None:
            members_no_join += 1
            continue
        # Evidence spans
        spans = _as_list(ev.get("evidence_spans"))
        for sp in spans:
            if not isinstance(sp, dict):
                continue
            field_val = sp.get("field")
            text_val = sp.get("text")
            if field_val not in ("title", "body") or not text_val:
                continue
            evidence.append(PromotionEvidence(
                article_id=m.article_id, event_index=m.event_index,
                field=field_val, text=str(text_val),
            ))
        # Entities (vehicles, weapons)
        for field_name, entity_type in entity_specs:
            for name in _as_list(ev.get(field_name)):
                if not name:
                    continue
                entities.append(PromotionEntity(
                    article_id=m.article_id, event_index=m.event_index,
                    entity_type=entity_type, entity_name=str(name),
                ))

    # --- numeric values from history ----------------------------------- #
    numeric_values: list[PromotionNumericValue] = []
    for h in history_by_incident.get(incident_id, []):
        numeric_values.append(PromotionNumericValue(
            article_id=h["article_id"], event_index=h["event_index"],
            metric_name=h["metric_name"], value=h["value"],
            unit=h.get("unit"), published_at=_to_dt(h.get("published_at")),
        ))

    # --- canonical fields --------------------------------------------- #
    top_conf = max((m.confidence for m in members), default=0.0)

    rec = PromotionRecord(
        incident_id=incident_id,
        event_type=event_type,  # type: ignore[arg-type]
        subtype=getattr(inc, "subtype", None) or None,
        canonical_date=_to_date(getattr(inc, "canonical_date", None)),
        earliest_published_at=_to_dt(getattr(inc, "earliest_published_at", None)),
        latest_published_at=_to_dt(getattr(inc, "latest_published_at", None)),
        country=canonical_loc.get("country"),
        division=canonical_loc.get("division"),
        district=canonical_loc.get("district"),
        upazila=canonical_loc.get("upazila"),
        location_text=canonical_loc.get("raw_text"),
        latitude=canonical_loc.get("latitude"),
        longitude=canonical_loc.get("longitude"),
        geonames_id=canonical_loc.get("geonames_id"),
        summary=str(inc.summary or "(no summary)"),
        member_count=int(inc.member_count),
        top_confidence=top_conf,
        source_publishers=sorted({p for p in publishers if p}),
        extraction_model=extraction_model,
        members=members,
        evidence=evidence,
        entities=entities,
        numeric_values=numeric_values,
    )
    return rec, members_no_join


def _to_dt(value: Any):
    if value is None or _is_nan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def _to_date(value: Any):
    if value is None or _is_nan(value):
        return None
    if hasattr(value, "date"):
        return value.date() if callable(value.date) else value
    return value


def _as_list(value: Any) -> list[Any]:
    """Return optional nested values as a list without truth-testing arrays."""
    if value is None or _is_nan(value):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        value = value.tolist()
        if value is None or _is_nan(value):
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
    return [value]


def _is_nan(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
