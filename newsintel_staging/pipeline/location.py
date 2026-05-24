"""Stage 09 — resolve free-text location strings to GeoNames features.

No LLM calls. For every verified event with a non-empty ``location_text``,
look it up against the bundled Bangladesh gazetteer and attach a
:class:`LocationMention`.

The notebook (``09_location_resolution.ipynb``) is the thin driver. This
module provides the batch helper + a small report.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from newsintel_staging.geo.gazetteer import BD_BBOX, Gazetteer
from newsintel_staging.schemas.base import LocationMention

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class LocationReport:
    """Counts emitted alongside the located parquet."""

    input_events: int
    events_with_location_text: int
    resolved_exact: int
    resolved_fuzzy: int
    unresolved: int
    outside_bd_bbox: int
    unresolved_reasons: dict[str, int] = field(default_factory=dict)
    per_type_resolved: dict[str, int] = field(default_factory=dict)

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


def resolve_locations_for_events(
    events_df: pd.DataFrame,
    gazetteer: Gazetteer,
) -> tuple[pd.DataFrame, LocationReport]:
    """For each event row, resolve its ``event['location_text']`` to a
    :class:`LocationMention`.

    Input expected: the verified-events parquet from notebook 08, with
    columns ``article_id, event_index, event_type, event(dict), …``.

    Output: same DataFrame, plus a ``location_mention`` column (dict or
    ``None``) and ``location_resolved`` bool.
    """
    required = {"article_id", "event_index", "event_type", "event"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(
            f"events_df missing required columns: {sorted(missing)}; "
            f"got {sorted(events_df.columns)}"
        )

    rows: list[dict[str, Any]] = []
    resolved_exact = 0
    resolved_fuzzy = 0
    unresolved = 0
    outside_bbox = 0
    with_text = 0
    unresolved_reasons: dict[str, int] = {}
    per_type_resolved: dict[str, int] = {}

    for src_row in events_df.itertuples(index=False):
        # Take a defensive copy of the event dict.
        ev = dict(src_row.event)
        loc_text = ev.get("location_text")
        out_row = {k: getattr(src_row, k) for k in events_df.columns}

        mention: LocationMention | None = None
        if loc_text:
            with_text += 1
            mention = gazetteer.resolve(str(loc_text))

            # BD-bbox sanity check (Q6=a, Bangladesh-only).
            if mention.latitude is not None and mention.longitude is not None:
                if not _within_bd_bbox(mention.latitude, mention.longitude):
                    outside_bbox += 1
                    mention = LocationMention(
                        raw_text=mention.raw_text,
                        unresolved_reason="outside_bd_bbox",
                    )

            if mention.geonames_id is not None:
                if mention.match_score >= 0.999:
                    resolved_exact += 1
                else:
                    resolved_fuzzy += 1
                per_type_resolved[src_row.event_type] = (
                    per_type_resolved.get(src_row.event_type, 0) + 1
                )
            else:
                unresolved += 1
                reason = mention.unresolved_reason or "unknown"
                unresolved_reasons[reason] = unresolved_reasons.get(reason, 0) + 1

        out_row["location_mention"] = (
            mention.model_dump(mode="json") if mention is not None else None
        )
        out_row["location_resolved"] = bool(
            mention is not None and mention.geonames_id is not None
        )
        rows.append(out_row)

    out_df = pd.DataFrame(rows)
    report = LocationReport(
        input_events=len(events_df),
        events_with_location_text=with_text,
        resolved_exact=resolved_exact,
        resolved_fuzzy=resolved_fuzzy,
        unresolved=unresolved,
        outside_bd_bbox=outside_bbox,
        unresolved_reasons=unresolved_reasons,
        per_type_resolved=per_type_resolved,
    )
    logger.info(
        "resolve_locations: %d events, %d had location_text → %d exact + %d fuzzy resolved, "
        "%d unresolved (%d outside BD bbox)",
        len(events_df), with_text, resolved_exact, resolved_fuzzy, unresolved, outside_bbox,
    )
    return out_df, report


def write_located_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d located event rows to %s", len(df), out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _within_bd_bbox(lat: float, lon: float) -> bool:
    return (
        BD_BBOX["lat_min"] <= lat <= BD_BBOX["lat_max"]
        and BD_BBOX["lon_min"] <= lon <= BD_BBOX["lon_max"]
    )
