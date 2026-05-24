"""Stage 11 — cluster normalized events into incidents.

No LLM calls. Pure-Python clustering using a deterministic composite
key per event:

    (event_type, subtype, geonames_id_or_unresolved, published_date_bucket)

Events sharing the same key collapse into one :class:`Incident`. Single
events that don't share a key with anything become their own incident
(size-1). The output is one parquet per event type plus a long-form
``incidents_number_history`` parquet.

Why this key
------------

For the first pass we keep clustering conservative — same type, same
subtype, same resolved location, same publication day. This avoids
over-merging (e.g., two unrelated accidents in different districts on
the same day stay separate). When you have more data, you can layer
fuzzy summary-similarity merging on top using rapidfuzz; the structure
here makes that incremental.

The output schemas are :class:`Incident` (one row per cluster) and
:class:`IncidentNumberHistory` (one row per numeric data point).
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from newsintel_staging.schemas.base import LocationMention
from newsintel_staging.schemas.incident import (
    Incident,
    IncidentMember,
    IncidentNumberHistory,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Subtype extractor — keep in sync with newsintel_staging.schemas.events
# --------------------------------------------------------------------------- #


_SUBTYPE_FIELD: dict[str, str] = {
    "accident":    "accident_subtype",
    "disaster":    "disaster_subtype",
    "crime":       "crime_subtype",
    "crop_report": "crop_name",  # use crop_name as the "subtype" for clustering
}

#: Per-event-type numeric fields tracked by IncidentNumberHistory.
_NUMERIC_FIELDS: dict[str, tuple[str, ...]] = {
    "accident":    ("death_count", "injury_count", "missing_count"),
    "disaster":    ("affected_count", "death_count", "injury_count", "displaced_count"),
    "crime":       ("victim_count", "suspect_count", "arrested_count"),
    "crop_report": ("area_hectares", "yield_value", "production_year"),
}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class ClusteringReport:
    """Summary counts emitted alongside the incident parquets."""

    input_events: int
    incidents_emitted: int
    incidents_by_type: dict[str, int] = field(default_factory=dict)
    member_count_histogram: dict[str, int] = field(default_factory=dict)  # "1": N, "2": M, ...
    multi_member_incidents: int = 0
    number_history_rows: int = 0
    events_with_unresolved_location: int = 0

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def cluster_events_into_incidents(
    events_df: pd.DataFrame,
    articles_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, ClusteringReport]:
    """Cluster the normalized events parquet into per-type incident DataFrames.

    Parameters
    ----------
    events_df:
        Output of notebook 10 (``s10_normalized_events.parquet``). Needs
        ``article_id, event_index, event_type, event(dict), location_mention(dict|None)``.
    articles_df:
        Cleaned articles (``s02_cleaned_articles.parquet``) — used for the
        ``published_at`` timestamp that orders members chronologically.

    Returns
    -------
    (incidents_by_type, number_history_df, report)
        ``incidents_by_type`` is a dict ``{event_type: incidents_dataframe}``.
        ``number_history_df`` is the long-form ``IncidentNumberHistory`` table.
    """
    required = {"article_id", "event_index", "event_type", "event"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(
            f"events_df missing required columns: {sorted(missing)}; "
            f"got {sorted(events_df.columns)}"
        )

    # Join in published_at per article. Handle empty articles_df gracefully.
    if articles_df.empty:
        pub_by_aid = pd.Series(dtype=object)
    else:
        pub_by_aid = articles_df.set_index("article_id")["published_at"]

    # --- Group events by cluster key ---------------------------------------- #
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    events_unresolved_loc = 0

    for src in events_df.itertuples(index=False):
        ev = dict(src.event)
        loc_mention = src.location_mention if "location_mention" in events_df.columns else None
        loc_mention = dict(loc_mention) if loc_mention is not None and not _is_nan(loc_mention) else None

        gid = loc_mention.get("geonames_id") if loc_mention else None
        if gid is None:
            events_unresolved_loc += 1
        geo_key = f"gid_{gid}" if gid is not None else "loc_unresolved"

        pub_at = pub_by_aid.get(src.article_id)
        date_bucket = pub_at.date().isoformat() if isinstance(pub_at, (pd.Timestamp, datetime)) and not pd.isna(pub_at) else "date_unknown"

        subtype_field = _SUBTYPE_FIELD.get(src.event_type)
        subtype = str(ev.get(subtype_field)) if subtype_field and ev.get(subtype_field) is not None else "no_subtype"

        key = (src.event_type, subtype, geo_key, date_bucket)
        buckets[key].append({
            "article_id": src.article_id,
            "event_index": int(src.event_index),
            "event_type": src.event_type,
            "event": ev,
            "location_mention": loc_mention,
            "published_at": pub_at if isinstance(pub_at, pd.Timestamp) else None,
            "subtype": subtype if subtype != "no_subtype" else None,
        })

    # --- Build incidents ---------------------------------------------------- #
    incidents_by_type: dict[str, list[Incident]] = defaultdict(list)
    history_rows: list[IncidentNumberHistory] = []
    member_count_hist: dict[str, int] = defaultdict(int)

    for key, members in buckets.items():
        event_type, _, _, _ = key
        incident_id = _make_incident_id(key)
        incident = _build_incident(incident_id, event_type, members)
        incidents_by_type[event_type].append(incident)
        member_count_hist[str(incident.member_count)] += 1
        # Number history
        history_rows.extend(_extract_number_history(incident_id, event_type, members))

    # --- Serialize to DataFrames ------------------------------------------- #
    incidents_dfs: dict[str, pd.DataFrame] = {}
    for et, incidents in incidents_by_type.items():
        rows = [_incident_to_row(inc) for inc in incidents]
        incidents_dfs[et] = pd.DataFrame(rows)

    history_df = (
        pd.DataFrame([h.model_dump(mode="json") for h in history_rows])
        if history_rows
        else pd.DataFrame(columns=[
            "incident_id", "event_type", "article_id", "event_index",
            "metric_name", "value", "unit", "published_at",
        ])
    )

    report = ClusteringReport(
        input_events=len(events_df),
        incidents_emitted=sum(len(v) for v in incidents_by_type.values()),
        incidents_by_type={et: len(v) for et, v in incidents_by_type.items()},
        member_count_histogram=dict(sorted(member_count_hist.items(), key=lambda kv: int(kv[0]))),
        multi_member_incidents=sum(1 for inc in _flatten(incidents_by_type) if inc.member_count > 1),
        number_history_rows=len(history_df),
        events_with_unresolved_location=events_unresolved_loc,
    )
    logger.info(
        "cluster: %d events → %d incidents across %d types "
        "(multi-member: %d, number_history rows: %d)",
        len(events_df), report.incidents_emitted, len(incidents_by_type),
        report.multi_member_incidents, len(history_df),
    )
    return incidents_dfs, history_df, report


def write_incident_parquets(
    incidents_by_type: dict[str, pd.DataFrame],
    history_df: pd.DataFrame,
    *,
    path_map: dict[str, Path],
    history_path: Path,
) -> None:
    """Persist per-type incidents + the number-history parquet.

    ``path_map`` keys must match the event_type strings ("accident", "disaster", …).
    Types missing from ``incidents_by_type`` are silently skipped (no events → no parquet).
    """
    for event_type, df in incidents_by_type.items():
        out = path_map.get(event_type)
        if out is None:
            logger.warning("No path configured for event_type=%r; skipping", event_type)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, engine="pyarrow", compression="snappy", index=False)
        logger.info("Wrote %d %s incidents to %s", len(df), event_type, out)

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_df.to_parquet(history_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d number_history rows to %s", len(history_df), history_path)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _make_incident_id(key: tuple) -> str:
    """Stable, deterministic id for a cluster key."""
    payload = "|".join(str(k) for k in key)
    return f"incident__{hashlib.md5(payload.encode('utf-8')).hexdigest()[:14]}"


def _build_incident(
    incident_id: str,
    event_type: str,
    members_raw: list[dict[str, Any]],
) -> Incident:
    """Construct a single Incident from its raw member dicts."""
    # Build IncidentMember Pydantic instances
    incident_members: list[IncidentMember] = []
    for m in members_raw:
        ev = m["event"]
        incident_members.append(IncidentMember(
            article_id=m["article_id"],
            event_index=m["event_index"],
            event_type=m["event_type"],
            published_at=m["published_at"],
            summary=str(ev.get("summary") or "(no summary)"),
            location_text=ev.get("location_text"),
            event_date_text=ev.get("event_date_text"),
            confidence=float(ev.get("confidence") or 0.0),
        ))

    # Canonical location: highest-confidence resolved member's location
    canonical_loc = _pick_canonical_location(members_raw)

    # Canonical date: earliest member published_at, as a date
    published_dates = [m["published_at"] for m in members_raw if m["published_at"] is not None]
    earliest = min(published_dates) if published_dates else None
    latest = max(published_dates) if published_dates else None
    canonical_date = earliest.date() if isinstance(earliest, pd.Timestamp) else (
        earliest.date() if isinstance(earliest, datetime) else None
    )

    # Subtype: any non-None subtype among members (they should all match since subtype is in the key)
    subtype = next((m["subtype"] for m in members_raw if m["subtype"]), None)

    # Summary: longest member summary
    longest_summary = max(
        (im.summary for im in incident_members), key=len, default="(no summary)"
    )

    return Incident(
        incident_id=incident_id,
        event_type=event_type,  # type: ignore[arg-type]
        subtype=subtype,
        canonical_location=canonical_loc,
        canonical_date=canonical_date,
        earliest_published_at=earliest if earliest else None,
        latest_published_at=latest if latest else None,
        member_count=len(incident_members),
        summary=longest_summary,
        members=incident_members,
    )


def _pick_canonical_location(members_raw: list[dict[str, Any]]) -> LocationMention | None:
    """Pick the highest-match-score resolved location across members."""
    best: dict[str, Any] | None = None
    best_score = -1.0
    for m in members_raw:
        loc = m.get("location_mention")
        if not loc or loc.get("geonames_id") is None:
            continue
        score = float(loc.get("match_score") or 0.0)
        if score > best_score:
            best = loc
            best_score = score
    if best is None:
        # No resolved location anywhere; preserve any raw_text from first member that had one.
        for m in members_raw:
            loc = m.get("location_mention")
            if loc and loc.get("raw_text"):
                return LocationMention.model_validate(loc)
        return None
    return LocationMention.model_validate(best)


def _extract_number_history(
    incident_id: str,
    event_type: str,
    members_raw: list[dict[str, Any]],
) -> list[IncidentNumberHistory]:
    """Emit one IncidentNumberHistory row per populated numeric field on each member."""
    fields = _NUMERIC_FIELDS.get(event_type, ())
    out: list[IncidentNumberHistory] = []
    for m in members_raw:
        ev = m["event"]
        for field_name in fields:
            v = ev.get(field_name)
            if v is None:
                continue
            try:
                value = float(v)
            except (TypeError, ValueError):
                continue
            unit = None
            if event_type == "crop_report" and field_name == "yield_value":
                unit = ev.get("yield_unit")
            out.append(IncidentNumberHistory(
                incident_id=incident_id,
                event_type=event_type,  # type: ignore[arg-type]
                article_id=m["article_id"],
                event_index=m["event_index"],
                metric_name=field_name,
                value=value,
                unit=unit,
                published_at=m["published_at"],
            ))
    return out


def _incident_to_row(inc: Incident) -> dict[str, Any]:
    """Serialize one Incident into a DataFrame row dict."""
    return {
        "incident_id": inc.incident_id,
        "event_type": str(inc.event_type),
        "subtype": inc.subtype,
        "canonical_location": (
            inc.canonical_location.model_dump(mode="json") if inc.canonical_location else None
        ),
        "canonical_date": inc.canonical_date,
        "earliest_published_at": inc.earliest_published_at,
        "latest_published_at": inc.latest_published_at,
        "member_count": inc.member_count,
        "summary": inc.summary,
        "members": [m.model_dump(mode="json") for m in inc.members],
    }


def _flatten(d: dict[str, list[Incident]]) -> list[Incident]:
    out: list[Incident] = []
    for v in d.values():
        out.extend(v)
    return out


def _is_nan(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
