"""Stage 08 — verify Pass-2 events against the source article.

No LLM. Two kinds of check per event:

1. **Span resolution.** For each ``EvidenceText`` the LLM emitted, locate
   the text inside the article's ``title`` or ``body`` and resolve it to a
   :class:`SourceSpan` with character offsets. Tries an exact match first,
   then a whitespace-normalized fallback. Spans that can't be located are
   recorded in ``failed_evidence_texts``.
2. **Numeric range sanity.** Per event type, every populated count /
   amount field is checked against a generous upper bound (e.g.,
   ``accident.death_count <= 1_000``). Range failures emit a warning;
   they do NOT drop the event — the LLM may have legitimately extracted
   a real-but-large number, and the warning surfaces them for review.

Output classification per event:

- ``"passed"``                  — at least one span resolved, no range warnings
- ``"passed_with_warnings"``    — at least one span resolved, range warnings present
- ``"dropped_no_spans_resolved"``  — no span could be located (all hallucinated)
- ``"dropped_missing_article"`` — the event's article_id isn't in cleaned articles

Only ``passed`` and ``passed_with_warnings`` events are written to the
output parquet. The report JSON records dropped counts and reasons.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from newsintel_staging.schemas.base import SourceSpan

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Range sanity config — generous upper bounds; failures only warn, not drop
# --------------------------------------------------------------------------- #


NUMERIC_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "accident": {
        "death_count":   (0, 1_000),
        "injury_count":  (0, 5_000),
        "missing_count": (0, 1_000),
    },
    "disaster": {
        "affected_count":  (0, 100_000_000),
        "death_count":     (0, 500_000),
        "injury_count":    (0, 1_000_000),
        "displaced_count": (0, 50_000_000),
    },
    "crime": {
        "victim_count":   (0, 5_000),
        "suspect_count":  (0, 500),
        "arrested_count": (0, 1_000),
    },
    "crop_report": {
        "area_hectares":   (0, 100_000_000),
        "yield_value":     (0, 1_000_000_000),
        "production_year": (1900, 2100),
    },
}


# --------------------------------------------------------------------------- #
# Report types
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class VerificationReport:
    """Summary counts emitted alongside the verified parquet."""

    input_events: int
    per_type_input: dict[str, int]
    passed: int
    passed_with_warnings: int
    dropped_no_spans_resolved: int
    dropped_missing_article: int
    span_resolution_rate: float       # passed / (passed + dropped_no_spans_resolved)
    range_warnings_by_field: dict[str, int]  # "accident.death_count" -> count

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def verify_pass2_events(
    events_df: pd.DataFrame,
    articles_df: pd.DataFrame,
) -> tuple[pd.DataFrame, VerificationReport]:
    """Verify a long-form Pass-2 events DataFrame.

    Parameters
    ----------
    events_df:
        Concatenated rows from ``05/06/07/07b_pass2_*.parquet`` —
        columns ``article_id, event_index, event, event_type``.
    articles_df:
        Cleaned articles parquet — must have ``article_id``, ``title``,
        ``body`` columns.

    Returns
    -------
    (verified_df, report)
        ``verified_df`` has the original 4 columns plus
        ``evidence_source_spans``, ``failed_evidence_texts``,
        ``range_warnings``, ``verification_status``.
    """
    required = {"article_id", "event_index", "event", "event_type"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(
            f"events_df missing required columns: {sorted(missing)}; "
            f"got {sorted(events_df.columns)}"
        )

    articles_idx = articles_df.set_index("article_id")[["title", "body"]]
    article_ids = set(articles_idx.index)

    # Per-type input counts
    per_type_input = events_df["event_type"].value_counts().to_dict()
    per_type_input = {str(k): int(v) for k, v in per_type_input.items()}

    rows: list[dict[str, Any]] = []
    range_warnings_counter: dict[str, int] = {}
    dropped_missing = 0
    dropped_no_spans = 0

    for raw in events_df.itertuples(index=False):
        aid = raw.article_id
        if aid not in article_ids:
            dropped_missing += 1
            continue

        title = articles_idx.at[aid, "title"] or ""
        body = articles_idx.at[aid, "body"] or ""
        ev = dict(raw.event)  # defensive copy

        # Parquet may hand us a numpy.ndarray for list[dict] columns —
        # truthy checks on those raise; coerce to a real list.
        raw_spans = ev.get("evidence_spans")
        raw_spans = list(raw_spans) if raw_spans is not None else []
        spans_resolved, failed_texts = _resolve_spans(
            raw_spans,
            title=title,
            body=body,
        )

        if not spans_resolved:
            dropped_no_spans += 1
            continue

        # Numeric range checks
        event_type = str(raw.event_type)
        warnings = _check_numeric_ranges(ev, event_type)
        for w in warnings:
            range_warnings_counter[w["field"]] = range_warnings_counter.get(w["field"], 0) + 1

        status = "passed_with_warnings" if warnings else "passed"
        rows.append(
            {
                "article_id": aid,
                "event_index": int(raw.event_index),
                "event_type": event_type,
                "event": ev,
                "evidence_source_spans": [s.model_dump(mode="json") for s in spans_resolved],
                "failed_evidence_texts": failed_texts,
                "range_warnings": [w["message"] for w in warnings],
                "verification_status": status,
            }
        )

    verified = pd.DataFrame(
        rows,
        columns=[
            "article_id", "event_index", "event_type", "event",
            "evidence_source_spans", "failed_evidence_texts",
            "range_warnings", "verification_status",
        ],
    )

    passed = int((verified["verification_status"] == "passed").sum()) if not verified.empty else 0
    passed_w = int((verified["verification_status"] == "passed_with_warnings").sum()) if not verified.empty else 0
    denom = passed + passed_w + dropped_no_spans
    rate = round((passed + passed_w) / denom, 4) if denom else 0.0

    report = VerificationReport(
        input_events=len(events_df),
        per_type_input=per_type_input,
        passed=passed,
        passed_with_warnings=passed_w,
        dropped_no_spans_resolved=dropped_no_spans,
        dropped_missing_article=dropped_missing,
        span_resolution_rate=rate,
        range_warnings_by_field=range_warnings_counter,
    )
    logger.info(
        "verify_pass2: %d events → %d passed (%d w/ warnings); "
        "dropped %d (no spans), %d (missing article); span resolution %.2f%%",
        len(events_df), passed + passed_w, passed_w,
        dropped_no_spans, dropped_missing, 100 * rate,
    )
    return verified, report


def write_verified_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d verified event rows to %s", len(df), out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


_WS_RE = re.compile(r"\s+")


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _resolve_spans(
    evidence_spans: list[dict[str, Any]],
    *,
    title: str,
    body: str,
) -> tuple[list[SourceSpan], list[str]]:
    """For each ``{field, text}`` citation, find offsets in title/body.

    Returns ``(resolved_spans, failed_texts)``.

    Match strategy: exact substring first, then whitespace-normalized
    fallback (collapse internal whitespace, strip ends). The whitespace
    fallback uses the FIRST normalized occurrence and back-projects to
    the most-likely original offsets.
    """
    resolved: list[SourceSpan] = []
    failed: list[str] = []

    for span_dict in evidence_spans:
        if not isinstance(span_dict, dict):
            continue
        field_name = span_dict.get("field")
        text = span_dict.get("text") or ""
        if field_name not in ("title", "body") or not text:
            failed.append(text)
            continue

        source = title if field_name == "title" else body

        # Exact match.
        idx = source.find(text)
        if idx >= 0:
            resolved.append(SourceSpan(
                field=field_name, start=idx, end=idx + len(text), text=text,
            ))
            continue

        # Whitespace-normalized fallback. Normalize both source and target,
        # find offset in normalized source, then walk back to original.
        norm_source = _normalize_ws(source)
        norm_text = _normalize_ws(text)
        if not norm_text:
            failed.append(text)
            continue
        n_idx = norm_source.find(norm_text)
        if n_idx < 0:
            failed.append(text)
            continue

        # Walk the original source preserving whitespace runs to find the
        # original start position corresponding to normalized n_idx.
        orig_start = _normalized_to_original_offset(source, n_idx)
        orig_end = _normalized_to_original_offset(source, n_idx + len(norm_text))
        if orig_start is None or orig_end is None or orig_end <= orig_start:
            failed.append(text)
            continue

        resolved.append(SourceSpan(
            field=field_name,
            start=orig_start,
            end=orig_end,
            text=source[orig_start:orig_end],  # use original casing/spacing
        ))

    return resolved, failed


def _normalized_to_original_offset(original: str, norm_offset: int) -> int | None:
    """Map a position in the WS-normalized form back to a position in the
    original string. Returns the original offset or ``None`` if the mapping
    walks off the end."""
    # Walk the original; count non-whitespace + single spaces between WS runs.
    norm_pos = 0
    i = 0
    n = len(original)
    while i < n:
        if norm_pos == norm_offset:
            return i
        ch = original[i]
        if ch.isspace():
            # Collapse a run of whitespace into a single normalized space.
            # Only counts as 1 normalized char if it's not at the start AND
            # not preceded already by a normalized space.
            if norm_pos > 0:  # leading WS produces no normalized chars
                norm_pos += 1
            # Skip to end of WS run.
            while i < n and original[i].isspace():
                i += 1
        else:
            norm_pos += 1
            i += 1
    # End of string reached.
    return n if norm_pos == norm_offset else None


def _check_numeric_ranges(
    event: dict[str, Any], event_type: str,
) -> list[dict[str, str]]:
    """Return a list of ``{"field": "...", "message": "..."}`` warnings."""
    bounds = NUMERIC_BOUNDS.get(event_type, {})
    warnings: list[dict[str, str]] = []
    for field_name, (lo, hi) in bounds.items():
        v = event.get(field_name)
        if v is None:
            continue
        try:
            v_num = float(v)
        except (TypeError, ValueError):
            warnings.append({
                "field": f"{event_type}.{field_name}",
                "message": f"{field_name}={v!r} is not numeric",
            })
            continue
        if v_num < lo or v_num > hi:
            warnings.append({
                "field": f"{event_type}.{field_name}",
                "message": f"{field_name}={v_num} outside plausible range [{lo}, {hi}]",
            })
    return warnings
