"""Load teacher-pipeline data into Postgres.

    python -m app.services.importers                # events (promotion payload)
    python -m app.services.importers events
    python -m app.services.importers articles       # member article bodies

`events` upserts news_events from 13_promotion_payload.parquet. `articles`
imports the bodies of the articles referenced by those incidents (a few
thousand, not the full corpus) from 02_cleaned_articles.parquet. Runnable inside
the backend container (DATABASE_URL and the /data mount are already wired); the
repo-root scripts/import_promotion_payload.py is the host-side events equivalent.
"""
from __future__ import annotations

import argparse

from app.db.session import SessionLocal
from app.services.importers.member_article_importer import MemberArticleImportService
from app.services.importers.promotion_importer import (
    DEFAULT_PAYLOAD,
    PromotionImportService,
)


def _run_events(db, args) -> str:
    r = PromotionImportService(db).import_payload(source=args.source, batch_size=args.batch_size)
    return (
        "import, promotion payload, "
        f"{r.total_rows:,} rows, {r.inserted:,} inserted, {r.updated:,} updated, "
        f"{r.skipped:,} skipped, {r.entities:,} entities, {r.evidence:,} evidence"
    )


def _run_articles(db, args) -> str:
    r = MemberArticleImportService(db).import_member_articles(batch_size=args.batch_size or 5000)
    return (
        "import, member articles, "
        f"{r.member_article_ids:,} referenced, {r.inserted:,} inserted, "
        f"{r.skipped_existing:,} already present, {r.missing_body:,} missing body, "
        f"{r.not_found:,} not found in corpus"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.services.importers", description=__doc__
    )
    parser.add_argument("target", nargs="?", default="events", choices=["events", "articles"])
    parser.add_argument("--source", help=f"events parquet (default: {DEFAULT_PAYLOAD})")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args(argv)

    db = SessionLocal()
    try:
        message = _run_events(db, args) if args.target == "events" else _run_articles(db, args)
    finally:
        db.close()

    print(message, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
