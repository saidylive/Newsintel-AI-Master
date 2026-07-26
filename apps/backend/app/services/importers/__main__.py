"""Load the teacher pipeline's promotion payload into Postgres.

    python -m app.services.importers                 # default parquet in STAGING_DIR
    python -m app.services.importers --source PATH    # explicit file

Runnable inside the backend container (where DATABASE_URL and the /data mount
are already wired). The repo-root ``scripts/import_promotion_payload.py`` is the
host-side equivalent.
"""
from __future__ import annotations

import argparse

from app.db.session import SessionLocal
from app.services.importers.promotion_importer import (
    DEFAULT_PAYLOAD,
    PromotionImportService,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.services.importers", description=__doc__
    )
    parser.add_argument("--source", help=f"parquet path (default: {DEFAULT_PAYLOAD})")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args(argv)

    db = SessionLocal()
    try:
        result = PromotionImportService(db).import_payload(
            source=args.source, batch_size=args.batch_size
        )
    finally:
        db.close()

    print(
        "import, promotion payload, "
        f"{result.total_rows:,} rows, "
        f"{result.inserted:,} inserted, {result.updated:,} updated, "
        f"{result.skipped:,} skipped, "
        f"{result.entities:,} entities, {result.evidence:,} evidence",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
