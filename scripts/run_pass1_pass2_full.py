"""End-to-end Pass-1 + Pass-2 driver for the 1,741 prefiltered articles.

Designed to be **resumable and re-runnable for free** thanks to two layers:

1. **Parquet-level resume**: reads existing ``s03_pass1_results.parquet`` /
   ``s05/s06/s07/s07b_pass2_*.parquet`` on startup, skips ``article_id``s
   already present.
2. **Cache-level skip**: every LLM call is hashed and the response is
   recorded in ``llm_calls.jsonl``. A re-run hits the cache, skipping the
   LLM call entirely (zero cost, zero latency).

Plus **mid-run checkpoint** — flushes parquet every CHECKPOINT_EVERY
articles so a Ctrl-C / OOM only loses up to that many classifications.

Run::

    python scripts/run_pass1_pass2_full.py

Progress is written to::

    data/llm_calls/run_full.log         # human-readable
    data/llm_calls/run_full.progress    # JSON heartbeat (every checkpoint)

Provider defaults to Ollama (free, local). Override with the same env
vars the notebooks honor (``STAGING_PASS1_PROVIDER`` etc.).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "staging"))

from _shared import setup  # noqa: E402

paths = setup()

import pandas as pd  # noqa: E402

from newsintel_staging.llm.cost_tracker import CostTracker  # noqa: E402
from newsintel_staging.llm.ollama_client import OllamaClient  # noqa: E402
from newsintel_staging.llm.pass1_client import Pass1Client  # noqa: E402
from newsintel_staging.llm.pass2_client import Pass2Client  # noqa: E402
from newsintel_staging.llm.response_cache import ResponseCache  # noqa: E402
from newsintel_staging.pipeline.pass1_runner import (  # noqa: E402
    pass1_outputs_to_dataframe,
    run_pass1,
    write_pass1_parquet,
)
from newsintel_staging.pipeline.pass2_runner import (  # noqa: E402
    pass2_outputs_to_dataframe,
    run_pass2,
    write_pass2_parquet,
)

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


PASS1_MODEL = os.environ.get("STAGING_PASS1_MODEL", "qwen2.5:7b-instruct")
PASS2_MODEL = os.environ.get("STAGING_PASS2_MODEL", "qwen2.5:7b-instruct")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CHECKPOINT_EVERY = int(os.environ.get("STAGING_CHECKPOINT_EVERY", "25"))

LOG_PATH = paths.llm_calls_dir / "run_full.log"
PROGRESS_PATH = paths.llm_calls_dir / "run_full.progress"


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


def _setup_log() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, mode="a"),
            logging.StreamHandler(sys.stderr),
        ],
        force=True,
    )
    return logging.getLogger("run_full")


log = _setup_log()


def _write_progress(stage: str, done: int, total: int, elapsed_s: float, extra: dict | None = None) -> None:
    pct = 100 * done / total if total else 100
    eta_s = ((total - done) * elapsed_s / done) if done else 0
    PROGRESS_PATH.write_text(json.dumps({
        "stage": stage,
        "done": done,
        "total": total,
        "pct": round(pct, 2),
        "elapsed_seconds": round(elapsed_s, 1),
        "eta_seconds": round(eta_s, 1),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
    }) + "\n")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _checkpoint_pass1(
    results, failures, attempted, *,
    existing_df, total: int, started_at: float,
):
    """Merge results with any existing parquet rows + write atomically."""
    new_df = pass1_outputs_to_dataframe(results)
    if existing_df is not None and not new_df.empty:
        merged = pd.concat([existing_df, new_df], ignore_index=True)
    elif existing_df is not None:
        merged = existing_df
    else:
        merged = new_df
    merged = merged.drop_duplicates(subset=["article_id"], keep="last").reset_index(drop=True)
    write_pass1_parquet(merged, paths.s03_pass1_results)
    elapsed = time.time() - started_at
    log.info(
        "  pass1 checkpoint: attempted=%d total_rows=%d failed=%d elapsed=%.0fs",
        attempted, len(merged), len(failures), elapsed,
    )
    _write_progress("pass1", attempted, total, elapsed,
                    extra={"new": len(new_df), "failures": len(failures)})


def _checkpoint_pass2(
    results, failures, attempted, *,
    existing_df, event_type: str, out_path: Path, total: int, started_at: float,
):
    new_df = pass2_outputs_to_dataframe(results, event_type=event_type)
    if existing_df is not None and not new_df.empty:
        merged = pd.concat([existing_df, new_df], ignore_index=True)
    elif existing_df is not None:
        merged = existing_df
    else:
        merged = new_df
    merged = merged.drop_duplicates(subset=["article_id", "event_index"], keep="last").reset_index(drop=True)
    write_pass2_parquet(merged, out_path)
    elapsed = time.time() - started_at
    log.info(
        "  pass2 %s checkpoint: attempted=%d total_rows=%d failed=%d elapsed=%.0fs",
        event_type, attempted, len(merged), len(failures), elapsed,
    )
    _write_progress(f"pass2_{event_type}", attempted, total, elapsed,
                    extra={"new": len(new_df), "failures": len(failures)})


# --------------------------------------------------------------------------- #
# Pass-1
# --------------------------------------------------------------------------- #


def run_pass1_stage() -> pd.DataFrame:
    log.info("=== Pass-1 stage starting ===")
    log.info("model=%s host=%s checkpoint_every=%d", PASS1_MODEL, HOST, CHECKPOINT_EVERY)

    # Source: prefilter output if present, else cleaned articles.
    if paths.s02b_prefilter_results.exists():
        src_path = paths.s02b_prefilter_results
        log.info("input: %s (Stage A prefiltered)", src_path.name)
    elif paths.s02_cleaned_articles.exists():
        src_path = paths.s02_cleaned_articles
        log.warning("input: %s (no prefilter — full 9,916 articles)", src_path.name)
    else:
        raise FileNotFoundError("Run notebook 01 + 02 + 02b first.")

    articles_df = pd.read_parquet(src_path)
    log.info("articles to classify: %d", len(articles_df))

    # Resume: skip article_ids already in s03 parquet.
    existing_df = pd.read_parquet(paths.s03_pass1_results) if paths.s03_pass1_results.exists() else None
    skip = set(existing_df["article_id"]) if existing_df is not None else set()
    log.info("already classified: %d (will resume)", len(skip))

    # Clients + cache.
    llm = OllamaClient(model=PASS1_MODEL, host=HOST)
    tracker = CostTracker(paths.llm_calls_log)
    cache = ResponseCache.from_log(paths.llm_calls_log)
    client = Pass1Client(llm, tracker, response_cache=cache)
    log.info("cache: %d entries loaded", len(cache))

    started_at = time.time()
    total = len(articles_df) - len(skip)
    if total <= 0:
        log.info("Nothing to do (all %d articles already classified)", len(articles_df))
        return existing_df if existing_df is not None else pd.DataFrame()

    results, failures, report = run_pass1(
        articles_df,
        client,
        skip_ids=skip,
        progress=False,
        checkpoint_every=CHECKPOINT_EVERY,
        checkpoint_callback=lambda r, f, a: _checkpoint_pass1(
            r, f, a, existing_df=existing_df, total=total, started_at=started_at,
        ),
    )
    log.info(
        "=== Pass-1 complete: requested=%d skipped=%d succeeded=%d failed=%d cache_hits=%d elapsed=%.0fs ===",
        report.requested, report.skipped, report.succeeded, report.failed,
        cache.stats.hits, time.time() - started_at,
    )

    # Re-read after final checkpoint to confirm.
    final_df = pd.read_parquet(paths.s03_pass1_results)
    log.info("final s03 row count: %d", len(final_df))
    return final_df


# --------------------------------------------------------------------------- #
# Pass-2 — one stage per type
# --------------------------------------------------------------------------- #


PASS2_PATHS = {
    "accident":    paths.s05_pass2_accident,
    "disaster":    paths.s06_pass2_disaster,
    "crop_report": paths.s07_pass2_crop_report,
    "crime":       paths.s07b_pass2_crime,
}


def run_pass2_stage(event_type: str, pass1_df: pd.DataFrame, articles_df: pd.DataFrame) -> None:
    log.info("=== Pass-2 %s starting ===", event_type)
    out_path = PASS2_PATHS[event_type]
    has_col = f"has_{event_type}"
    target_ids = set(pass1_df[pass1_df[has_col].astype(bool)]["article_id"])
    target_df = articles_df[articles_df["article_id"].isin(target_ids)].reset_index(drop=True)
    log.info("targets: %d (%s positives from Pass-1)", len(target_df), event_type)

    if target_df.empty:
        log.info("nothing to extract for %s", event_type)
        return

    existing_df = pd.read_parquet(out_path) if out_path.exists() else None
    skip = set(existing_df["article_id"]) if existing_df is not None else set()
    log.info("already extracted: %d", len(skip))

    llm = OllamaClient(model=PASS2_MODEL, host=HOST)
    tracker = CostTracker(paths.llm_calls_log)
    cache = ResponseCache.from_log(paths.llm_calls_log)
    client = Pass2Client(llm, tracker, response_cache=cache)
    log.info("cache: %d entries", len(cache))

    total = len(target_df) - len(skip)
    if total <= 0:
        log.info("Pass-2 %s: nothing to do (all targets already extracted)", event_type)
        return

    started_at = time.time()
    results, failures, report = run_pass2(
        target_df,
        client,
        event_type=event_type,
        skip_ids=skip,
        progress=False,
        checkpoint_every=CHECKPOINT_EVERY,
        checkpoint_callback=lambda r, f, a: _checkpoint_pass2(
            r, f, a,
            existing_df=existing_df, event_type=event_type, out_path=out_path,
            total=total, started_at=started_at,
        ),
    )
    log.info(
        "=== Pass-2 %s complete: requested=%d skipped=%d succeeded=%d failed=%d cache_hits=%d elapsed=%.0fs ===",
        event_type, report.requested, report.skipped, report.succeeded, report.failed,
        cache.stats.hits, time.time() - started_at,
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    log.info("######################################################")
    log.info("# Pass-1 + Pass-2 full driver — Ollama, resumable")
    log.info("######################################################")
    t0 = time.time()

    # Pass-1
    pass1_df = run_pass1_stage()

    # Pass-2 — one stage per type, only running on Pass-1-positive articles.
    if paths.s02_cleaned_articles.exists():
        articles_df = pd.read_parquet(paths.s02_cleaned_articles)
    else:
        log.error("Missing %s — Pass-2 can't run", paths.s02_cleaned_articles)
        return 1

    for event_type in ("accident", "disaster", "crop_report", "crime"):
        run_pass2_stage(event_type, pass1_df, articles_df)

    elapsed = time.time() - t0
    log.info("######################################################")
    log.info("# All done in %.0fs (%.1f minutes)", elapsed, elapsed / 60)
    log.info("######################################################")
    _write_progress("complete", 1, 1, elapsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
