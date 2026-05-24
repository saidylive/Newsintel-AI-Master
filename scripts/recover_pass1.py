"""Recover the deleted ``03_pass1_results.parquet`` by re-running Pass-1
against the same 751 articles you originally processed.

How we know it's 751: the LLM call log
(``data/llm_calls/llm_calls.jsonl``) recorded every Pass-1 call from
your earlier run, including the ``article_id`` of each. We just filter
``02_cleaned_articles.parquet`` to those ids and run Pass-1 again with
the same model + prompts.

Resumable: writes a partial parquet every CHECKPOINT_EVERY articles so a
crash / Ctrl-C only loses up to that many calls. Re-running the script
picks up where it left off (the script's resume logic is the same one
that's in notebook 03).

Logs progress to ``data/llm_calls/recover_pass1.log`` so the user can tail it.
"""

from __future__ import annotations

import json
import logging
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
from newsintel_staging.pipeline.pass1_runner import (  # noqa: E402
    pass1_outputs_to_dataframe,
    write_pass1_parquet,
)

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

MODEL = "qwen2.5:7b-instruct"  # same model as the lost run
HOST = "http://localhost:11434"
CHECKPOINT_EVERY = 25  # flush parquet after every N attempted articles

LOG_PATH = paths.llm_calls_dir / "recover_pass1.log"
PROGRESS_PATH = paths.llm_calls_dir / "recover_pass1.progress"


# --------------------------------------------------------------------------- #
# Setup logging to both file and stderr (so the harness sees it)
# --------------------------------------------------------------------------- #


def _setup_log() -> logging.Logger:
    log_fmt = "%(asctime)s %(levelname)-7s %(message)s"
    handlers = [
        logging.FileHandler(LOG_PATH, mode="a"),
        logging.StreamHandler(sys.stderr),
    ]
    logging.basicConfig(level=logging.INFO, format=log_fmt, handlers=handlers, force=True)
    return logging.getLogger("recover_pass1")


log = _setup_log()


def _write_progress(rows_done: int, total: int, elapsed_s: float) -> None:
    """Lightweight progress beacon for tail-watching."""
    pct = 100 * rows_done / total if total else 100
    eta_s = ((total - rows_done) * elapsed_s / rows_done) if rows_done else 0
    PROGRESS_PATH.write_text(
        json.dumps({
            "rows_done": rows_done,
            "total": total,
            "pct": round(pct, 2),
            "elapsed_seconds": round(elapsed_s, 1),
            "eta_seconds": round(eta_s, 1),
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }) + "\n"
    )


# --------------------------------------------------------------------------- #
# Main recovery
# --------------------------------------------------------------------------- #


def main() -> int:
    log.info("=== Pass-1 recovery start ===")
    log.info("model=%s host=%s", MODEL, HOST)

    # 1. Extract the article_ids that were Pass-1'd in the lost run.
    log.info("Reading llm_calls.jsonl to find the 751 lost article_ids ...")
    if not paths.llm_calls_log.is_file():
        log.error("Missing llm_calls log: %s", paths.llm_calls_log)
        return 1
    target_ids: set[str] = set()
    with paths.llm_calls_log.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("pass") == "pass1" and row.get("article_id"):
                target_ids.add(row["article_id"])
    log.info("found %d unique article_ids in the log", len(target_ids))

    # 2. Load cleaned articles, filter to target ids.
    log.info("Loading %s ...", paths.s02_cleaned_articles)
    articles_full = pd.read_parquet(paths.s02_cleaned_articles)
    log.info("cleaned articles total: %d", len(articles_full))
    target_df = articles_full[articles_full["article_id"].isin(target_ids)].reset_index(drop=True)
    log.info("target articles to process: %d", len(target_df))
    if len(target_df) == 0:
        log.error("No matching article_ids — bailing.")
        return 1

    # 3. Resume from existing s03_pass1_results.parquet if present.
    if paths.s03_pass1_results.exists():
        existing = pd.read_parquet(paths.s03_pass1_results)
        skip = set(existing["article_id"])
        log.info("resume: skipping %d already-classified articles", len(skip))
    else:
        existing = None
        skip = set()

    todo = target_df[~target_df["article_id"].isin(skip)].reset_index(drop=True)
    log.info("articles left to classify: %d", len(todo))
    if len(todo) == 0:
        log.info("All target articles already classified — nothing to do.")
        return 0

    # 4. Build LLM client + tracker.
    llm = OllamaClient(model=MODEL, host=HOST)
    tracker = CostTracker(paths.llm_calls_log)
    client = Pass1Client(llm, tracker)

    # 5. Loop with checkpointing.
    results: list = list(existing.to_dict("records")) if existing is not None else []
    new_results = []
    failures = []
    t0 = time.time()
    attempted = 0

    for idx, raw in enumerate(todo.itertuples(index=False), start=1):
        from newsintel_staging.schemas.article import CanonicalArticle
        article = CanonicalArticle(
            article_id=raw.article_id,
            title=raw.title,
            body=raw.body,
            url=raw.url,
            source=raw.source,
            published_at=getattr(raw, "published_at", None),
            collected_at=getattr(raw, "collected_at", None),
            language=getattr(raw, "language", "en"),
            body_hash=raw.body_hash,
            word_count=int(raw.word_count),
        )
        try:
            out = client.classify(article)
            new_results.append(out)
            attempted += 1
        except Exception as exc:  # noqa: BLE001
            failures.append({"article_id": raw.article_id, "error": str(exc)})
            log.warning("classify failed for %s: %s", raw.article_id, exc)
            attempted += 1

        # Periodic progress + checkpoint.
        if idx % CHECKPOINT_EVERY == 0 or idx == len(todo):
            elapsed = time.time() - t0
            rate = attempted / elapsed if elapsed else 0
            eta_s = (len(todo) - idx) / rate if rate else 0
            log.info(
                "  [%d/%d] %.1f%% rate=%.2f a/s  elapsed=%.1fs  eta=%.1fs  new=%d  failed=%d",
                idx, len(todo), 100 * idx / len(todo),
                rate, elapsed, eta_s, len(new_results), len(failures),
            )
            _write_progress(idx, len(todo), elapsed)
            # Flush parquet now so a Ctrl-C doesn't lose progress.
            try:
                df_new = pass1_outputs_to_dataframe(new_results)
                if existing is not None and not df_new.empty:
                    merged = pd.concat([existing, df_new], ignore_index=True)
                elif existing is not None:
                    merged = existing
                else:
                    merged = df_new
                merged = merged.drop_duplicates(subset=["article_id"], keep="last").reset_index(drop=True)
                write_pass1_parquet(merged, paths.s03_pass1_results)
                log.info("  checkpoint: wrote %d rows to %s", len(merged), paths.s03_pass1_results.name)
            except Exception as exc:  # noqa: BLE001
                log.error("  checkpoint write failed: %s", exc)

    elapsed_total = time.time() - t0
    log.info("=== Pass-1 recovery complete ===")
    log.info("attempted=%d  succeeded=%d  failed=%d  elapsed=%.1fs", attempted, len(new_results), len(failures), elapsed_total)

    if failures:
        log.warning("failures (first 5):")
        for f in failures[:5]:
            log.warning("  - %s: %s", f["article_id"], f["error"][:140])

    # Final final write (defensive — last checkpoint may already match).
    df_new = pass1_outputs_to_dataframe(new_results)
    if existing is not None and not df_new.empty:
        merged = pd.concat([existing, df_new], ignore_index=True)
    elif existing is not None:
        merged = existing
    else:
        merged = df_new
    merged = merged.drop_duplicates(subset=["article_id"], keep="last").reset_index(drop=True)
    write_pass1_parquet(merged, paths.s03_pass1_results)
    log.info("final: %d total rows in %s", len(merged), paths.s03_pass1_results)

    _write_progress(len(todo), len(todo), elapsed_total)
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
