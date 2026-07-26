#!/usr/bin/env python
"""Load the teacher pipeline's promotion payload into Postgres.

    python scripts/import_promotion_payload.py                 # default parquet
    python scripts/import_promotion_payload.py --source PATH    # explicit file

Reads ``13_promotion_payload.parquet`` (one clustered incident per row) and
upserts ``news_events`` (+ entities + evidence), keyed on ``incident_id``.
Idempotent — re-running updates in place, never duplicates. Runs from the repo
(uses the backend's DATABASE_URL) or inside the backend container.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the backend package importable when run from the repo root.
_BACKEND = Path(__file__).resolve().parents[1] / "apps" / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.db.session import SessionLocal  # noqa: E402
from app.services.importers.promotion_importer import (  # noqa: E402
    DEFAULT_PAYLOAD,
    PromotionImportService,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
