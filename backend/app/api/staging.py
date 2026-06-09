import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/staging", tags=["staging"])

_STAGING = Path(__file__).parent.parent.parent.parent / "data" / "staging"


def _read(filename: str) -> pd.DataFrame:
    path = _STAGING / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Staging file not found: {filename}")
    return pd.read_parquet(path)


def _safe(v: Any) -> Any:
    """Convert numpy/pandas scalars and arrays to JSON-serialisable Python types."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if math.isnan(float(v)) else float(v)
    if isinstance(v, np.ndarray):
        return [_safe(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {k: _safe(vv) for k, vv in v.items()}
    if isinstance(v, list):
        return [_safe(x) for x in v]
    return v


_articles_df: "pd.DataFrame | None" = None


def _get_articles_df() -> "pd.DataFrame":
    global _articles_df
    if _articles_df is None:
        path = _STAGING / "02_cleaned_articles.parquet"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Articles parquet not found")
        _articles_df = pd.read_parquet(path, columns=["article_id", "title", "body"])
    return _articles_df


@router.get("/events")
def get_events() -> list[dict]:
    df = _read("13_promotion_payload.parquet")
    scalar_cols = [
        "incident_id", "event_type", "subtype", "canonical_date",
        "earliest_published_at", "district", "division", "country",
        "location_text", "summary", "member_count",
        "top_confidence", "latitude", "longitude",
    ]
    records = df[scalar_cols].fillna("").to_dict(orient="records")
    publishers_col = df["source_publishers"].tolist()
    for rec, pub in zip(records, publishers_col):
        rec["source_publishers"] = (
            [str(p) for p in pub.tolist()] if hasattr(pub, "tolist")
            else ([str(p) for p in pub] if pub else [])
        )
    return records


@router.get("/articles/{external_id}")
def get_staging_article(external_id: str) -> dict:
    df = _get_articles_df()
    row = df[df["article_id"] == external_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Article not found: {external_id}")
    r = row.iloc[0]
    return {
        "article_id": external_id,
        "title": None if pd.isna(r["title"]) else str(r["title"]),
        "body":  None if pd.isna(r["body"])  else str(r["body"]),
    }


@router.get("/events/{incident_id}")
def get_event_detail(incident_id: str) -> dict:
    df = _read("13_promotion_payload.parquet")
    row = df[df["incident_id"] == incident_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Event not found: {incident_id}")
    r = row.iloc[0]
    return {k: _safe(v) for k, v in r.items()}


@router.get("/metrics")
def get_metrics() -> list[dict]:
    df = _read("11_incidents_number_history.parquet")
    cols = ["incident_id", "event_type", "metric_name", "value", "published_at"]
    return df[cols].fillna("").to_dict(orient="records")


@router.get("/prefilter")
def get_prefilter() -> dict:
    df = _read("02b_prefilter_decisions.parquet")
    return {
        "total": len(df),
        "kept": int(df["kept"].sum()),
        "dropped": int((~df["kept"]).sum()),
    }
