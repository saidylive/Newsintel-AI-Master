"""Mark prefilter-rejected articles in article_pipeline_logs.

Reads 02b_prefilter_decisions.parquet and upserts a pipeline log row with
status='filtered' for every article where kept=False. Articles where kept=True
are left untouched so the batch pipeline will pick them up.

Usage (inside the backend container):
    python seed/import_prefilter_decisions.py [--parquet /data/staging/02b_prefilter_decisions.parquet]

Safe to re-run — uses ON CONFLICT DO UPDATE.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.db.session import SessionLocal          # noqa: E402
from app.models.article import Article           # noqa: E402
from app.models.pipeline_log import ArticlePipelineLog  # noqa: E402

BATCH_SIZE = 2000
DEFAULT_PARQUET = Path("/data/staging/02b_prefilter_decisions.parquet")


def run(parquet_path: Path) -> None:
    print(f"Loading {parquet_path} …")
    decisions = pd.read_parquet(parquet_path)
    print(f"  Total rows: {len(decisions):,}")

    rejected = decisions[decisions["kept"] == False].copy()  # noqa: E712
    print(f"  Rejected (kept=False): {len(rejected):,}")
    print(f"  Passed   (kept=True):  {int((decisions['kept'] == True).sum()):,}")  # noqa: E712

    # external_id → internal article.id map
    print("Building external_id → article.id map …")
    db = SessionLocal()
    try:
        # Fetch all (external_id, id) pairs in chunks
        ext_to_internal: dict[str, int] = {}
        offset = 0
        chunk = 5000
        while True:
            rows = db.execute(
                select(Article.external_id, Article.id)
                .where(Article.external_id.is_not(None))
                .offset(offset)
                .limit(chunk)
            ).all()
            if not rows:
                break
            for ext_id, art_id in rows:
                ext_to_internal[ext_id] = art_id
            offset += chunk
            if offset % 100_000 == 0:
                print(f"  … loaded {offset:,} mappings")

        print(f"  Loaded {len(ext_to_internal):,} external_id mappings")

        # Filter rejected to only those that exist in the DB
        rejected["_article_id"] = rejected["article_id"].map(ext_to_internal)
        matched = rejected.dropna(subset=["_article_id"])
        matched = matched.copy()
        matched["_article_id"] = matched["_article_id"].astype(int)
        missing = len(rejected) - len(matched)
        matched = matched.drop_duplicates(subset=["_article_id"], keep="last")
        print(f"  Matched: {len(matched):,}  |  Not in DB: {missing:,}")

        # Bulk upsert in batches
        total_upserted = 0
        batches = [matched.iloc[i:i + BATCH_SIZE] for i in range(0, len(matched), BATCH_SIZE)]
        t0 = time.perf_counter()

        for i, batch in enumerate(batches):
            rows = []
            for _, r in batch.iterrows():
                kw_hits = r.get("keyword_hits")
                try:
                    kw_list = kw_hits.tolist() if hasattr(kw_hits, "tolist") else list(kw_hits or [])
                except Exception:
                    kw_list = []
                rows.append({
                    "article_id":        int(r["_article_id"]),
                    "status":            "filtered",
                    "last_stage":        "prefilter",
                    "prefilter_types":   kw_list,
                    "pass1_event_types": [],
                    "events_saved":      0,
                    "error_message":     r.get("drop_reason") or None,
                    "processing_ms":     None,
                })

            stmt = pg_insert(ArticlePipelineLog).values(rows)
            stmt = stmt.on_conflict_do_update(
                constraint="uq_pipeline_log_article",
                set_={
                    "status":          stmt.excluded.status,
                    "last_stage":      stmt.excluded.last_stage,
                    "prefilter_types": stmt.excluded.prefilter_types,
                    "events_saved":    stmt.excluded.events_saved,
                    "error_message":   stmt.excluded.error_message,
                    "updated_at":      func.now(),
                },
            )
            db.execute(stmt)
            db.commit()

            total_upserted += len(rows)
            elapsed = time.perf_counter() - t0
            rate = total_upserted / elapsed
            pct = 100 * (i + 1) / len(batches)
            print(f"  [{pct:5.1f}%] {total_upserted:,} upserted  ({rate:.0f} rows/s)", end="\r")

        print(f"\nDone. {total_upserted:,} filtered log entries upserted in {time.perf_counter() - t0:.1f}s")

    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    args = parser.parse_args()
    if not args.parquet.exists():
        print(f"ERROR: {args.parquet} not found", file=sys.stderr)
        sys.exit(1)
    run(args.parquet)


if __name__ == "__main__":
    main()
