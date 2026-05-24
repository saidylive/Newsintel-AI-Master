from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/staging", tags=["staging"])

_STAGING = Path(__file__).parent.parent.parent.parent / "data" / "staging"


def _read(filename: str) -> pd.DataFrame:
    path = _STAGING / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Staging file not found: {filename}")
    return pd.read_parquet(path)


@router.get("/events")
def get_events() -> list[dict]:
    df = _read("13_promotion_payload.parquet")
    cols = [
        "incident_id", "event_type", "subtype", "canonical_date",
        "district", "division", "country", "summary", "member_count",
        "top_confidence", "latitude", "longitude",
    ]
    return df[cols].fillna("").to_dict(orient="records")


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
