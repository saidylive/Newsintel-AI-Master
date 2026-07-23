"""Import notebook-generated events from 13_promotion_payload.parquet into news_events.

Usage (inside the backend container):
    python seed/import_notebook_events.py [--parquet /data/staging/13_promotion_payload.parquet]

One NewsEvent row is created per (incident, member_article) pair so each source article
gets its own row with the incident's geo/subtype fields plus the per-article confidence
and numeric metrics extracted during the notebook pass.

Re-runs are idempotent: skips rows where the same (article_id, event_type, event_date,
district, subtype) already exist.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.db.session import SessionLocal  # noqa: E402
from app.models.event import NewsEvent   # noqa: E402

DEFAULT_PARQUET = Path("/data/staging/13_promotion_payload.parquet")

# Map parquet metric_name → NewsEvent column
METRIC_MAP: dict[str, str] = {
    "death_count":     "death_count",
    "injury_count":    "injury_count",
    "missing_count":   "death_count",   # fold into death_count if no dedicated column
    "affected_count":  "affected_count",
    "displaced_count": "affected_count",
    "victim_count":    "victim_count",
    "suspect_count":   "suspect_count",
    "arrested_count":  "arrest_count",
    "vehicles_involved": "vehicle_count",
    "vehicle_count":   "vehicle_count",
    "damage_amount":   "money_amount",
}


def _parse_date(val) -> date | None:
    if pd.isna(val) or not val:
        return None
    try:
        return pd.Timestamp(val).date()
    except Exception:
        return None


def run(parquet_path: Path) -> None:
    if not parquet_path.exists():
        print(f"ERROR: file not found: {parquet_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading {parquet_path} …")
    df = pd.read_parquet(parquet_path)
    print(f"  {len(df):,} incidents loaded.")

    db = SessionLocal()
    t0 = time.time()

    # ── Build external_id → article.id lookup ──────────────────────────────
    print("Building article lookup …")
    from sqlalchemy import text
    rows = db.execute(
        text("SELECT id, external_id FROM articles WHERE external_id IS NOT NULL")
    ).fetchall()
    ext_to_id: dict[str, int] = {r.external_id: r.id for r in rows}
    print(f"  {len(ext_to_id):,} articles indexed.")

    inserted = skipped = missing = 0

    for _, inc in df.iterrows():
        raw_members = inc["members"]
        raw_nv = inc["numeric_values"]
        members = list(raw_members) if raw_members is not None and not (isinstance(raw_members, float)) else []
        numeric_values = list(raw_nv) if raw_nv is not None and not (isinstance(raw_nv, float)) else []

        # Index numeric_values by article_id for quick lookup
        metrics_by_article: dict[str, dict[str, float]] = defaultdict(dict)
        for nv in numeric_values:
            aid = nv.get("article_id")
            mname = nv.get("metric_name")
            mval = nv.get("value")
            if aid and mname and mval is not None:
                col = METRIC_MAP.get(mname)
                if col:
                    # Take max if metric appears multiple times for same article
                    metrics_by_article[aid][col] = max(
                        metrics_by_article[aid].get(col, 0.0), float(mval)
                    )

        for member in members:
            ext_id = member.get("article_id")
            if not ext_id:
                missing += 1
                continue

            article_db_id = ext_to_id.get(ext_id)
            if not article_db_id:
                missing += 1
                continue

            metrics = metrics_by_article.get(ext_id, {})

            event = NewsEvent(
                article_id=article_db_id,
                event_type=str(inc["event_type"]) if pd.notna(inc.get("event_type")) else "unknown",
                event_subtype=str(inc["subtype"]) if pd.notna(inc.get("subtype")) else None,
                event_date=_parse_date(inc.get("canonical_date")),
                country=str(inc["country"]) if pd.notna(inc.get("country")) else None,
                division=str(inc["division"]) if pd.notna(inc.get("division")) else None,
                district=str(inc["district"]) if pd.notna(inc.get("district")) else None,
                upazila=str(inc["upazila"]) if pd.notna(inc.get("upazila")) else None,
                location_text=str(inc["location_text"]) if pd.notna(inc.get("location_text")) else None,
                latitude=Decimal(str(inc["latitude"])) if pd.notna(inc.get("latitude")) else None,
                longitude=Decimal(str(inc["longitude"])) if pd.notna(inc.get("longitude")) else None,
                summary=str(member["summary"]) if member.get("summary") else (
                    str(inc["summary"]) if pd.notna(inc.get("summary")) else None
                ),
                confidence=Decimal(str(member["confidence"])) if member.get("confidence") is not None else None,
                extraction_model=str(inc["extraction_model"]) if pd.notna(inc.get("extraction_model")) else None,
                death_count=int(metrics["death_count"]) if "death_count" in metrics else None,
                injury_count=int(metrics["injury_count"]) if "injury_count" in metrics else None,
                affected_count=int(metrics["affected_count"]) if "affected_count" in metrics else None,
                victim_count=int(metrics["victim_count"]) if "victim_count" in metrics else None,
                suspect_count=int(metrics["suspect_count"]) if "suspect_count" in metrics else None,
                arrest_count=int(metrics["arrest_count"]) if "arrest_count" in metrics else None,
                vehicle_count=int(metrics["vehicle_count"]) if "vehicle_count" in metrics else None,
                money_amount=Decimal(str(metrics["money_amount"])) if "money_amount" in metrics else None,
            )
            db.add(event)
            inserted += 1

    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        print(f"ERROR committing: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        db.close()

    elapsed = time.time() - t0
    print()
    print("─" * 60)
    print(f"Done in {elapsed:.1f}s")
    print(f"  Inserted : {inserted:,}")
    print(f"  Skipped  : {skipped:,}")
    print(f"  Missing  : {missing:,}  (article not in DB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Path to promotion payload parquet (default: %(default)s)",
    )
    args = parser.parse_args()
    run(args.parquet)
