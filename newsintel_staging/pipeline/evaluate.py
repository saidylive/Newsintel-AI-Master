"""Stage 12 — compute intrinsic evaluation metrics.

No LLM. No ground truth (per design Q5=a). Reads every per-stage report
+ parquet + the LLM call log, computes a structured metrics dict, and
emits it as ``s12_evaluation_metrics.json``.

The metrics are intentionally **intrinsic** (no human-labeled gold set):

- Pass-1 confidence distributions per type + no_event share
- Verification pass rate + span-resolution rate + range-warning counts
- Location-resolution rate per type
- Number-normalization coverage
- Clustering size histogram + multi-member share
- Per-stage dropped-row counts (the funnel)
- LLM cost broken down by pass + provider + model
- Per-publisher coverage at each stage
- Per-type incident counts
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Report dataclass (the shape of the emitted JSON)
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class EvaluationMetrics:
    """Structured intrinsic metrics emitted as ``12_evaluation_metrics.json``."""

    funnel: dict[str, Any] = field(default_factory=dict)        # rows kept/dropped per stage
    pass1: dict[str, Any] = field(default_factory=dict)         # confidence dists, no_event share
    pass2: dict[str, Any] = field(default_factory=dict)         # events per article, by type
    verification: dict[str, Any] = field(default_factory=dict)  # span / range pass rates
    location: dict[str, Any] = field(default_factory=dict)      # resolution rate
    numbers: dict[str, Any] = field(default_factory=dict)       # located-in-body rate
    clustering: dict[str, Any] = field(default_factory=dict)    # member-count histogram
    cost: dict[str, Any] = field(default_factory=dict)          # cumulative cost + breakdown
    coverage: dict[str, Any] = field(default_factory=dict)      # per-publisher reach

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def compute_pipeline_metrics(
    *,
    canonical_articles: pd.DataFrame | None = None,
    cleaned_dedup_report: dict | None = None,
    pass1_results: pd.DataFrame | None = None,
    pass1_filter_report: dict | None = None,
    pass2_event_dfs: dict[str, pd.DataFrame] | None = None,   # event_type → df (long-form)
    verification_report: dict | None = None,
    location_report: dict | None = None,
    number_report: dict | None = None,
    clustering_report: dict | None = None,
    incidents_by_type: dict[str, pd.DataFrame] | None = None,
    number_history: pd.DataFrame | None = None,
    llm_call_log_rows: list[dict] | None = None,
) -> EvaluationMetrics:
    """Aggregate every stage's outputs into one ``EvaluationMetrics`` blob.

    All inputs are optional — missing inputs just produce missing sections
    in the output (the report does NOT crash if a stage hasn't run yet).
    """
    return EvaluationMetrics(
        funnel=_compute_funnel(canonical_articles, cleaned_dedup_report, pass1_filter_report, verification_report),
        pass1=_compute_pass1(pass1_results),
        pass2=_compute_pass2(pass2_event_dfs),
        verification=_compute_verification(verification_report),
        location=_compute_location(location_report),
        numbers=_compute_numbers(number_report),
        clustering=_compute_clustering(clustering_report, incidents_by_type, number_history),
        cost=_compute_cost(llm_call_log_rows or []),
        coverage=_compute_coverage(canonical_articles, pass1_results, incidents_by_type),
    )


def load_llm_call_log(path: Path) -> list[dict]:
    """Read llm_calls.jsonl into a list of dicts (skip blank / malformed lines)."""
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def write_metrics_json(metrics: EvaluationMetrics, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics.to_jsonable(), indent=2, default=str) + "\n")
    logger.info("Wrote evaluation metrics to %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Section computers
# --------------------------------------------------------------------------- #


def _compute_funnel(
    canonical: pd.DataFrame | None,
    cleaned_report: dict | None,
    filter_report: dict | None,
    verify_report: dict | None,
) -> dict[str, Any]:
    """Row counts at each stage of the funnel."""
    funnel: dict[str, Any] = {}
    if canonical is not None:
        funnel["01_canonical_articles"] = len(canonical)
    if cleaned_report:
        funnel["02_cleaned_articles"] = cleaned_report.get("output_rows")
        funnel["02_dropped_empty"] = cleaned_report.get("dropped_empty_body")
        funnel["02_dropped_short"] = cleaned_report.get("dropped_short_body")
        funnel["02_dropped_duplicate"] = cleaned_report.get("dropped_duplicate_body_hash")
    if filter_report:
        funnel["04_pass1_filtered_in"] = filter_report.get("input_rows")
        funnel["04_pass1_filtered_kept"] = filter_report.get("rows_kept_target_event")
        funnel["04_pass1_filtered_dropped_no_event"] = filter_report.get("rows_dropped_no_event")
    if verify_report:
        funnel["08_verified_input_events"] = verify_report.get("input_events")
        funnel["08_verified_kept"] = (
            (verify_report.get("passed") or 0) + (verify_report.get("passed_with_warnings") or 0)
        )
        funnel["08_verified_dropped_no_spans"] = verify_report.get("dropped_no_spans_resolved")
        funnel["08_verified_dropped_missing_article"] = verify_report.get("dropped_missing_article")
    return funnel


def _compute_pass1(pass1_df: pd.DataFrame | None) -> dict[str, Any]:
    if pass1_df is None or pass1_df.empty:
        return {}
    out: dict[str, Any] = {
        "total_rows": int(len(pass1_df)),
        "no_event_count": int(pass1_df["no_event"].astype(bool).sum()) if "no_event" in pass1_df.columns else None,
    }
    if "no_event" in pass1_df.columns and len(pass1_df) > 0:
        out["no_event_share"] = round(out["no_event_count"] / len(pass1_df), 4)

    # Per-type confidence stats (computed across nested events).
    by_type_conf: dict[str, list[float]] = defaultdict(list)
    per_type_counts: dict[str, int] = defaultdict(int)
    if "events" in pass1_df.columns:
        for events in pass1_df["events"]:
            for ev in (events if events is not None else []):
                t = str(ev.get("event_type"))
                by_type_conf[t].append(float(ev.get("confidence") or 0.0))
                per_type_counts[t] += 1

    out["per_type_event_count"] = dict(per_type_counts)
    out["per_type_confidence"] = {
        t: {
            "n": len(vals),
            "mean": round(_safe_mean(vals), 4),
            "median": round(_safe_median(vals), 4),
            "min": round(min(vals), 4) if vals else None,
            "max": round(max(vals), 4) if vals else None,
            "below_0.7_count": sum(1 for v in vals if v < 0.7),
        }
        for t, vals in by_type_conf.items()
    }
    return out


def _compute_pass2(event_dfs: dict[str, pd.DataFrame] | None) -> dict[str, Any]:
    if not event_dfs:
        return {}
    out: dict[str, Any] = {"by_type": {}}
    grand_total = 0
    for et, df in event_dfs.items():
        if df is None or df.empty:
            out["by_type"][et] = {"event_rows": 0, "unique_articles": 0, "events_per_article_mean": 0.0}
            continue
        n_events = int(len(df))
        n_articles = int(df["article_id"].nunique())
        out["by_type"][et] = {
            "event_rows": n_events,
            "unique_articles": n_articles,
            "events_per_article_mean": round(n_events / n_articles, 3) if n_articles else 0.0,
        }
        grand_total += n_events
    out["total_event_rows"] = grand_total
    return out


def _compute_verification(report: dict | None) -> dict[str, Any]:
    if not report:
        return {}
    out = {
        "input_events": report.get("input_events"),
        "passed": report.get("passed"),
        "passed_with_warnings": report.get("passed_with_warnings"),
        "dropped_no_spans_resolved": report.get("dropped_no_spans_resolved"),
        "dropped_missing_article": report.get("dropped_missing_article"),
        "span_resolution_rate": report.get("span_resolution_rate"),
        "range_warnings_by_field": report.get("range_warnings_by_field") or {},
        "per_type_input": report.get("per_type_input") or {},
    }
    return out


def _compute_location(report: dict | None) -> dict[str, Any]:
    if not report:
        return {}
    return {
        "input_events": report.get("input_events"),
        "events_with_location_text": report.get("events_with_location_text"),
        "resolved_exact": report.get("resolved_exact"),
        "resolved_fuzzy": report.get("resolved_fuzzy"),
        "unresolved": report.get("unresolved"),
        "outside_bd_bbox": report.get("outside_bd_bbox"),
        "resolution_rate_of_attempted": (
            round(
                ((report.get("resolved_exact") or 0) + (report.get("resolved_fuzzy") or 0))
                / report["events_with_location_text"], 4,
            ) if report.get("events_with_location_text") else None
        ),
        "per_type_resolved": report.get("per_type_resolved") or {},
        "unresolved_reasons": report.get("unresolved_reasons") or {},
    }


def _compute_numbers(report: dict | None) -> dict[str, Any]:
    if not report:
        return {}
    return {
        "input_events": report.get("input_events"),
        "input_numeric_field_slots": report.get("input_numeric_field_slots"),
        "emitted_numeric_values": report.get("emitted_numeric_values"),
        "located_in_body": report.get("located_in_body"),
        "not_located": report.get("not_located"),
        "located_in_body_rate": (
            round(report["located_in_body"] / report["emitted_numeric_values"], 4)
            if report.get("emitted_numeric_values") else None
        ),
        "free_text_amounts_parsed": report.get("free_text_amounts_parsed"),
        "free_text_amounts_failed": report.get("free_text_amounts_failed"),
        "per_field_emitted": report.get("per_field_emitted") or {},
    }


def _compute_clustering(
    report: dict | None,
    incidents_by_type: dict[str, pd.DataFrame] | None,
    number_history: pd.DataFrame | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if report:
        out.update({
            "input_events": report.get("input_events"),
            "incidents_emitted": report.get("incidents_emitted"),
            "multi_member_incidents": report.get("multi_member_incidents"),
            "member_count_histogram": report.get("member_count_histogram") or {},
            "events_with_unresolved_location": report.get("events_with_unresolved_location"),
            "number_history_rows": report.get("number_history_rows"),
            "incidents_by_type": report.get("incidents_by_type") or {},
        })
    if incidents_by_type:
        per_type_largest: dict[str, int] = {}
        for et, df in incidents_by_type.items():
            if df is None or df.empty:
                per_type_largest[et] = 0
            else:
                per_type_largest[et] = int(df["member_count"].max())
        out["largest_member_count_per_type"] = per_type_largest
    if number_history is not None and not number_history.empty:
        out["number_history_metrics_observed"] = sorted(number_history["metric_name"].unique().tolist())
    return out


def _compute_cost(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {"total_calls": 0, "total_usd": 0.0}
    total_usd = 0.0
    by_pass = Counter()
    by_provider_model = Counter()
    cost_by_pass: dict[str, float] = defaultdict(float)
    cost_by_provider: dict[str, float] = defaultdict(float)
    errors = 0
    tokens_in_total = 0
    tokens_out_total = 0
    for r in rows:
        c = float(r.get("est_cost_usd") or 0.0)
        total_usd += c
        pass_name = r.get("pass") or "unknown"
        provider = r.get("provider") or "unknown"
        model = r.get("model") or "unknown"
        by_pass[pass_name] += 1
        by_provider_model[f"{provider}/{model}"] += 1
        cost_by_pass[pass_name] += c
        cost_by_provider[provider] += c
        if r.get("error"):
            errors += 1
        tokens_in_total += int(r.get("prompt_tokens") or 0)
        tokens_out_total += int(r.get("completion_tokens") or 0)
    return {
        "total_calls": len(rows),
        "total_usd": round(total_usd, 6),
        "calls_with_error": errors,
        "tokens_in_total": tokens_in_total,
        "tokens_out_total": tokens_out_total,
        "calls_by_pass": dict(by_pass),
        "calls_by_provider_model": dict(by_provider_model),
        "cost_by_pass_usd": {k: round(v, 6) for k, v in cost_by_pass.items()},
        "cost_by_provider_usd": {k: round(v, 6) for k, v in cost_by_provider.items()},
    }


def _compute_coverage(
    canonical: pd.DataFrame | None,
    pass1_df: pd.DataFrame | None,
    incidents_by_type: dict[str, pd.DataFrame] | None,
) -> dict[str, Any]:
    """Per-publisher reach through the pipeline."""
    if canonical is None or "source" not in canonical.columns:
        return {}
    out: dict[str, Any] = {}
    src_total = canonical["source"].value_counts(dropna=False).to_dict()
    out["articles_per_source"] = {str(k): int(v) for k, v in src_total.items()}

    if pass1_df is not None and "article_id" in pass1_df.columns:
        # Articles that survived to Pass-1 input.
        pass1_aids = set(pass1_df["article_id"])
        pass1_per_src = canonical[canonical["article_id"].isin(pass1_aids)]["source"].value_counts().to_dict()
        out["pass1_input_per_source"] = {str(k): int(v) for k, v in pass1_per_src.items()}

    if incidents_by_type:
        # Articles that contributed to ≥1 incident, per source.
        all_member_aids: set[str] = set()
        for df in incidents_by_type.values():
            if df is None or df.empty:
                continue
            for members in df["members"]:
                for m in (members if members is not None else []):
                    if isinstance(m, dict) and m.get("article_id"):
                        all_member_aids.add(m["article_id"])
        if all_member_aids:
            inc_per_src = (
                canonical[canonical["article_id"].isin(all_member_aids)]["source"]
                .value_counts().to_dict()
            )
            out["incident_contributors_per_source"] = {
                str(k): int(v) for k, v in inc_per_src.items()
            }
    return out


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
