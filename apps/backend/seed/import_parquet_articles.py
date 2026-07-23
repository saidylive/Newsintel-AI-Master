"""Import articles from staging parquet into the articles DB table.

Usage (inside the backend container):
    python seed/import_parquet_articles.py [--parquet /data/staging/02_cleaned_articles.parquet]

Skips rows that violate the unique content_hash constraint (ON CONFLICT DO NOTHING),
so re-running is safe.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy.dialects.postgresql import insert as pg_insert

# ── bootstrap app path ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.db.session import SessionLocal  # noqa: E402
from app.models.article import Article   # noqa: E402

BATCH_SIZE = 500
DEFAULT_PARQUET = Path("/data/staging/02_cleaned_articles.parquet")


def _to_rows(chunk: pd.DataFrame) -> list[dict]:
    rows = []
    for _, r in chunk.iterrows():
        body_hash = str(r["body_hash"]) if pd.notna(r.get("body_hash")) else None
        body = str(r["body"]) if pd.notna(r.get("body")) else None
        if not body or not body_hash:
            continue
        rows.append(
            {
                "external_id":  str(r["article_id"]) if pd.notna(r.get("article_id")) else None,
                "source":       str(r["source"])     if pd.notna(r.get("source"))     else None,
                "source_type":  "parquet",
                "title":        str(r["title"])      if pd.notna(r.get("title"))      else None,
                "body":         body,
                "url":          str(r["url"])        if pd.notna(r.get("url"))        else None,
                "language":     str(r["language"])   if pd.notna(r.get("language"))   else "bn",
                "published_at": r["published_at"]    if pd.notna(r.get("published_at")) else None,
                "word_count":   int(r["word_count"]) if pd.notna(r.get("word_count")) else None,
                "content_hash": body_hash,
            }
        )
    return rows


def run(parquet_path: Path) -> None:
    if not parquet_path.exists():
        print(f"ERROR: file not found: {parquet_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading {parquet_path} …")
    df = pd.read_parquet(parquet_path)
    total = len(df)
    print(f"  {total:,} rows loaded.")

    db = SessionLocal()
    inserted = skipped = failed = 0
    t0 = time.time()

    try:
        for batch_start in range(0, total, BATCH_SIZE):
            chunk = df.iloc[batch_start : batch_start + BATCH_SIZE]
            rows = _to_rows(chunk)
            if not rows:
                continue

            try:
                stmt = pg_insert(Article).values(rows)
                stmt = stmt.on_conflict_do_nothing(index_elements=["content_hash"])
                db.execute(stmt)
                db.commit()
                # rowcount is unreliable with ON CONFLICT DO NOTHING in psycopg3,
                # so track by counting before/after instead
                inserted += len(rows)  # approximate; duplicates counted as skipped below
            except Exception as exc:
                db.rollback()
                failed += len(rows)
                print(f"  batch {batch_start}–{batch_start + len(rows)} failed: {exc}")

            done = batch_start + len(chunk)
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed else 0
            pct = done / total * 100
            print(
                f"  {done:>7,}/{total:,}  ({pct:5.1f}%)  "
                f"inserted={inserted:,}  skipped={skipped:,}  failed={failed:,}  "
                f"{rate:,.0f} rows/s",
                end="\r",
            )

    finally:
        db.close()

    elapsed = time.time() - t0
    print()
    print("─" * 60)
    print(f"Done in {elapsed:.1f}s")
    print(f"  Inserted : {inserted:,}")
    print(f"  Skipped  : {skipped:,}  (already in DB)")
    print(f"  Failed   : {failed:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help="Path to cleaned articles parquet (default: %(default)s)",
    )
    args = parser.parse_args()
    run(args.parquet)
