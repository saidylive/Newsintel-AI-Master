"""Pipeline audit endpoint — returns full data-flow statistics across all staging stages."""

import json
import logging
from pathlib import Path

import pandas as pd
from fastapi import APIRouter

router = APIRouter(prefix="/audit", tags=["audit"])
logger = logging.getLogger(__name__)

_STAGING = Path(__file__).parent.parent.parent.parent / "data" / "staging"
_LLM_CALLS = Path(__file__).parent.parent.parent.parent / "data" / "llm_calls" / "llm_calls.jsonl"


def _parquet_len(filename: str) -> int | None:
    p = _STAGING / filename
    if not p.exists():
        return None
    try:
        return len(pd.read_parquet(p, columns=["article_id"] if filename != "13_promotion_payload.parquet" else ["incident_id"]))
    except Exception:
        return len(pd.read_parquet(p))


def _read_json(filename: str) -> dict:
    p = _STAGING / filename
    if not p.exists():
        return {}
    return json.loads(p.read_text())


@router.get("/pipeline")
def get_pipeline_audit() -> dict:
    # ── Stage counts ────────────────────────────────────────────────────────
    raw_count = _parquet_len("01_canonical_articles.parquet")
    cleaned_count = _parquet_len("02_cleaned_articles.parquet")
    prefilter_count = _parquet_len("02b_prefilter_results.parquet")
    pass1_count = _parquet_len("03_pass1_results.parquet")
    pass1_filtered_count = _parquet_len("04_pass1_filtered.parquet")
    verified_count = _parquet_len("08_verified_events.parquet")
    final_count = _parquet_len("13_promotion_payload.parquet")

    pass2_counts = {
        "accident": _parquet_len("05_pass2_accident.parquet") or 0,
        "disaster": _parquet_len("06_pass2_disaster.parquet") or 0,
        "crop_report": _parquet_len("07_pass2_crop_report.parquet") or 0,
        "crime": _parquet_len("07b_pass2_crime.parquet") or 0,
    }
    pass2_total = sum(pass2_counts.values())

    funnel = [
        {"stage": "raw",           "label": "Raw Crawled",        "count": raw_count},
        {"stage": "cleaned",       "label": "Dedup & Cleaned",     "count": cleaned_count},
        {"stage": "prefiltered",   "label": "Prefilter Passed",    "count": prefilter_count},
        {"stage": "pass1_total",   "label": "Pass 1 Classified",   "count": pass1_count},
        {"stage": "pass1_events",  "label": "Pass 1 Events Found", "count": pass1_filtered_count},
        {"stage": "pass2",         "label": "Pass 2 Extracted",    "count": pass2_total},
        {"stage": "verified",      "label": "Verified Events",     "count": verified_count},
        {"stage": "final",         "label": "Final Incidents",     "count": final_count},
    ]

    # ── Language & source breakdown ─────────────────────────────────────────
    language_breakdown: dict[str, int] = {}
    source_breakdown: list[dict] = []
    try:
        df02 = pd.read_parquet(_STAGING / "02_cleaned_articles.parquet", columns=["language", "source"])
        if "language" in df02.columns:
            language_breakdown = df02["language"].fillna("unknown").value_counts().to_dict()
        if "source" in df02.columns:
            source_breakdown = [
                {"source": str(s), "count": int(c)}
                for s, c in df02["source"].value_counts().head(10).items()
            ]
    except Exception as exc:
        logger.warning("Could not read 02_cleaned_articles: %s", exc)

    # ── Prefilter stats (from JSON report) ──────────────────────────────────
    prefilter_report = _read_json("02b_prefilter_report.json")

    # ── Pass 1 stats ────────────────────────────────────────────────────────
    pass1_stats: dict = {}
    pass1_filter_report = _read_json("04_pass1_filter_report.json")
    try:
        df03 = pd.read_parquet(_STAGING / "03_pass1_results.parquet")
        total_classified = len(df03)
        no_event = int(df03["no_event"].sum()) if "no_event" in df03.columns else 0
        pass1_stats = {
            "total_classified": total_classified,
            "no_event": no_event,
            "has_event": total_classified - no_event,
            "by_type": pass1_filter_report.get("per_type_counts", {}),
        }
    except Exception as exc:
        logger.warning("Could not read 03_pass1_results: %s", exc)

    # ── Final incidents by type ──────────────────────────────────────────────
    final_by_type: dict[str, int] = {}
    try:
        df13 = pd.read_parquet(_STAGING / "13_promotion_payload.parquet", columns=["event_type"])
        final_by_type = df13["event_type"].value_counts().to_dict()
    except Exception as exc:
        logger.warning("Could not read 13_promotion_payload: %s", exc)

    # ── LLM cost summary ────────────────────────────────────────────────────
    llm_cost: dict = {"total_calls": 0, "total_cost_usd": 0.0, "total_tokens": 0, "by_pass": {}}
    if _LLM_CALLS.exists():
        try:
            calls = [json.loads(l) for l in _LLM_CALLS.read_text().splitlines() if l.strip()]
            by_pass: dict[str, dict] = {}
            for c in calls:
                p = c.get("pass", "unknown")
                by_pass.setdefault(p, {"calls": 0, "cost_usd": 0.0, "tokens": 0})
                by_pass[p]["calls"] += 1
                by_pass[p]["cost_usd"] += c.get("est_cost_usd") or 0.0
                by_pass[p]["tokens"] += c.get("total_tokens") or 0
            llm_cost = {
                "total_calls": len(calls),
                "total_cost_usd": round(sum(c.get("est_cost_usd") or 0 for c in calls), 6),
                "total_tokens": sum(c.get("total_tokens") or 0 for c in calls),
                "by_pass": {
                    k: {**v, "cost_usd": round(v["cost_usd"], 6)}
                    for k, v in by_pass.items()
                },
            }
        except Exception as exc:
            logger.warning("Could not parse llm_calls.jsonl: %s", exc)

    return {
        "funnel": funnel,
        "language_breakdown": language_breakdown,
        "source_breakdown": source_breakdown,
        "prefilter": prefilter_report,
        "pass1": pass1_stats,
        "pass2": pass2_counts,
        "final_by_type": final_by_type,
        "llm_cost": llm_cost,
    }
