"""Run the full Pass-1 + Pass-2 pipeline against the prefilter output.

Resume-safe:
- Every 25 articles, the partial parquet is flushed to disk. A Ctrl-C
  loses at most 25 articles of in-flight work.
- On restart, we re-read the existing parquet and skip article_ids
  already in it. Combined with the ResponseCache (which scans
  ``llm_calls.jsonl``), no LLM call is ever repeated for the same
  (model, messages) pair.

Stages:
1. Pass-1 over every row in ``02b_prefilter_results.parquet``
   → ``03_pass1_results.parquet``
2. Apply notebook-04's filter
   → ``04_pass1_filtered.parquet``
3. Pass-2 per type (accident / disaster / crop_report / crime) on
   the type-filtered subset
   → ``05/06/07/07b_pass2_*.parquet``

Defaults: Ollama qwen2.5:7b-instruct, no fallback. Override via the
standard env vars (``STAGING_PASS1_PROVIDER`` etc.).

Outputs to ``data/staging/`` and append-logs every call to
``data/llm_calls/llm_calls.jsonl`` (which the cache reads on next start).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "staging"))

from _shared import setup  # noqa: E402

paths = setup()

import pandas as pd  # noqa: E402

from newsintel_staging.llm.cost_tracker import CostTracker  # noqa: E402
from newsintel_staging.llm.groq_client import GroqClient  # noqa: E402
from newsintel_staging.llm.ollama_client import OllamaClient  # noqa: E402
from newsintel_staging.llm.openrouter_client import OpenRouterClient  # noqa: E402
from newsintel_staging.llm.pass1_client import Pass1Client  # noqa: E402
from newsintel_staging.llm.pass2_client import Pass2Client  # noqa: E402
from newsintel_staging.llm.response_cache import ResponseCache  # noqa: E402
from newsintel_staging.pipeline.pass1_review import (  # noqa: E402
    filter_pass1_to_targets,
    write_pass1_filtered_parquet,
)
from newsintel_staging.pipeline.pass1_runner import (  # noqa: E402
    pass1_outputs_to_dataframe,
    write_pass1_parquet,
)
from newsintel_staging.pipeline.pass2_runner import (  # noqa: E402
    pass2_outputs_to_dataframe,
    write_pass2_parquet,
)
from newsintel_staging.schemas.article import CanonicalArticle  # noqa: E402

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

LOG_PATH = paths.llm_calls_dir / "run_full_pipeline.log"
PROGRESS_PATH = paths.llm_calls_dir / "run_full_pipeline.progress"
CHECKPOINT_EVERY = 25

PROVIDER = os.environ.get("STAGING_PASS1_PROVIDER", "ollama")
PRIMARY_MODEL = os.environ.get("STAGING_PASS1_MODEL", "qwen2.5:7b-instruct")
PASS2_PROVIDER = os.environ.get("STAGING_PASS2_PROVIDER", PROVIDER)
PASS2_MODEL = os.environ.get("STAGING_PASS2_MODEL", PRIMARY_MODEL)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

PASS2_PATH_MAP: dict[str, Path] = {
    "accident": paths.s05_pass2_accident,
    "disaster": paths.s06_pass2_disaster,
    "crop_report": paths.s07_pass2_crop_report,
    "crime": paths.s07b_pass2_crime,
}

PASS2_FILTER_COL: dict[str, str] = {
    "accident": "has_accident",
    "disaster": "has_disaster",
    "crop_report": "has_crop_report",
    "crime": "has_crime",
}


# --------------------------------------------------------------------------- #
# Logging setup
# --------------------------------------------------------------------------- #


def _setup_log() -> logging.Logger:
    log_fmt = "%(asctime)s %(levelname)-7s %(message)s"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(LOG_PATH, mode="a"), logging.StreamHandler(sys.stderr)]
    logging.basicConfig(level=logging.INFO, format=log_fmt, handlers=handlers, force=True)
    logging.getLogger("newsintel_staging").setLevel(logging.INFO)
    return logging.getLogger("run_full_pipeline")


log = _setup_log()


def _write_progress(stage: str, done: int, total: int, elapsed_s: float) -> None:
    pct = 100 * done / total if total else 100
    eta_s = ((total - done) * elapsed_s / done) if done else 0
    PROGRESS_PATH.write_text(
        json.dumps({
            "stage": stage,
            "done": done,
            "total": total,
            "pct": round(pct, 2),
            "elapsed_seconds": round(elapsed_s, 1),
            "eta_seconds": round(eta_s, 1),
        }) + "\n"
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _build_llm(provider: str, model: str):
    if provider == "ollama":
        return OllamaClient(model=model, host=OLLAMA_HOST)
    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY missing")
        return GroqClient(api_key=api_key, model=model)
    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY missing")
        return OpenRouterClient(api_key=api_key, model=model)
    raise ValueError(f"unknown provider: {provider!r}; choose 'groq', 'openrouter', or 'ollama'.")


def _row_to_canonical(row) -> CanonicalArticle:
    return CanonicalArticle(
        article_id=row.article_id,
        title=row.title,
        body=row.body,
        url=row.url,
        source=row.source,
        published_at=getattr(row, "published_at", None),
        collected_at=getattr(row, "collected_at", None),
        language=getattr(row, "language", "en"),
        body_hash=row.body_hash,
        word_count=int(row.word_count),
    )


# --------------------------------------------------------------------------- #
# Stage runners — with checkpointing
# --------------------------------------------------------------------------- #


def run_pass1(articles_df: pd.DataFrame, cache: ResponseCache) -> pd.DataFrame:
    """Pass-1 over every article. Skips already-classified ids; checkpoints every 25."""
    out_path = paths.s03_pass1_results

    if out_path.exists():
        existing = pd.read_parquet(out_path)
        already_done = set(existing["article_id"])
        log.info("pass1 resume: %d articles already classified", len(already_done))
    else:
        existing = None
        already_done = set()

    todo = articles_df[~articles_df["article_id"].isin(already_done)].reset_index(drop=True)
    log.info("pass1: %d articles to classify (cache has %d prior entries)", len(todo), len(cache))
    if todo.empty:
        log.info("pass1 already complete; nothing to do.")
        return existing if existing is not None else pd.DataFrame()

    llm = _build_llm(PROVIDER, PRIMARY_MODEL)
    tracker = CostTracker(paths.llm_calls_log)
    client = Pass1Client(llm, tracker, response_cache=cache)

    new_results: list = []
    failed: list[str] = []
    t0 = time.time()

    for idx, raw in enumerate(todo.itertuples(index=False), start=1):
        article = _row_to_canonical(raw)
        try:
            out = client.classify(article)
            new_results.append(out)
        except Exception as exc:  # noqa: BLE001
            log.warning("pass1 failed for %s: %s", raw.article_id, exc)
            failed.append(raw.article_id)

        if idx % CHECKPOINT_EVERY == 0 or idx == len(todo):
            elapsed = time.time() - t0
            _flush_pass1(existing, new_results, out_path)
            _write_progress("pass1", idx, len(todo), elapsed)
            rate = idx / elapsed if elapsed else 0
            eta = (len(todo) - idx) / rate if rate else 0
            log.info(
                "  [pass1 %d/%d] %.1f%%  rate=%.2f a/s  elapsed=%.1fs  eta=%.1fs  ok=%d  failed=%d  cache_hits=%d",
                idx, len(todo), 100 * idx / len(todo),
                rate, elapsed, eta, len(new_results), len(failed), cache.stats.hits,
            )

    log.info("pass1 done. %d new + %d previously done = %d total",
             len(new_results), len(already_done), len(new_results) + len(already_done))
    return pd.read_parquet(out_path)


def _flush_pass1(existing: pd.DataFrame | None, new_results: list, out_path: Path) -> None:
    new_df = pass1_outputs_to_dataframe(new_results)
    if existing is not None and not new_df.empty:
        merged = pd.concat([existing, new_df], ignore_index=True)
    elif existing is not None:
        merged = existing
    else:
        merged = new_df
    merged = merged.drop_duplicates(subset=["article_id"], keep="last").reset_index(drop=True)
    write_pass1_parquet(merged, out_path)


def run_pass1_filter(pass1_df: pd.DataFrame) -> pd.DataFrame:
    """Apply notebook-04's filter. Always re-runs (fast)."""
    log.info("running notebook-04 filter ...")
    filtered, report = filter_pass1_to_targets(pass1_df)
    write_pass1_filtered_parquet(filtered, paths.s04_pass1_filtered)
    paths.s04_pass1_filter_report.write_text(
        json.dumps(report.to_jsonable(), indent=2) + "\n"
    )
    log.info("filter: %d → %d kept (%s)", report.input_rows, report.rows_kept_target_event, report.per_type_counts)
    return filtered


def run_pass2_for_type(
    event_type: str,
    filtered_df: pd.DataFrame,
    articles_df: pd.DataFrame,
    cache: ResponseCache,
) -> None:
    """Pass-2 over articles where ``has_<event_type>=True``. Resume + checkpoint."""
    filt_col = PASS2_FILTER_COL[event_type]
    out_path = PASS2_PATH_MAP[event_type]

    if filt_col not in filtered_df.columns:
        log.warning("pass2 %s: filter column %s missing — skipping", event_type, filt_col)
        return

    target_ids = filtered_df[filtered_df[filt_col].astype(bool)]["article_id"].tolist()
    target_df = articles_df[articles_df["article_id"].isin(target_ids)].reset_index(drop=True)

    if out_path.exists():
        existing = pd.read_parquet(out_path)
        already_done = set(existing["article_id"])
        log.info("pass2 %s resume: %d already done", event_type, len(already_done))
    else:
        existing = None
        already_done = set()

    todo = target_df[~target_df["article_id"].isin(already_done)].reset_index(drop=True)
    log.info("pass2 %s: %d articles to process", event_type, len(todo))
    if todo.empty:
        log.info("pass2 %s already complete; nothing to do.", event_type)
        return

    llm = _build_llm(PASS2_PROVIDER, PASS2_MODEL)
    tracker = CostTracker(paths.llm_calls_log)
    client = Pass2Client(llm, tracker, response_cache=cache)

    new_results: list = []
    failed: list[str] = []
    t0 = time.time()

    for idx, raw in enumerate(todo.itertuples(index=False), start=1):
        article = _row_to_canonical(raw)
        try:
            out = client.extract(article, event_type)
            new_results.append(out)
        except Exception as exc:  # noqa: BLE001
            log.warning("pass2 %s failed for %s: %s", event_type, raw.article_id, exc)
            failed.append(raw.article_id)

        if idx % CHECKPOINT_EVERY == 0 or idx == len(todo):
            elapsed = time.time() - t0
            _flush_pass2(event_type, existing, new_results, out_path)
            _write_progress(f"pass2_{event_type}", idx, len(todo), elapsed)
            rate = idx / elapsed if elapsed else 0
            eta = (len(todo) - idx) / rate if rate else 0
            log.info(
                "  [pass2 %s %d/%d] %.1f%%  rate=%.2f a/s  eta=%.1fs  ok=%d  failed=%d  cache_hits=%d",
                event_type, idx, len(todo), 100 * idx / len(todo),
                rate, eta, len(new_results), len(failed), cache.stats.hits,
            )

    log.info("pass2 %s done. %d events extracted (%d failed)", event_type,
             sum(len(getattr(r, "events", [])) for r in new_results), len(failed))


def _flush_pass2(event_type: str, existing: pd.DataFrame | None, new_results: list, out_path: Path) -> None:
    new_df = pass2_outputs_to_dataframe(new_results, event_type=event_type)
    if existing is not None and not new_df.empty:
        merged = pd.concat([existing, new_df], ignore_index=True)
    elif existing is not None:
        merged = existing
    else:
        merged = new_df
    merged = merged.drop_duplicates(subset=["article_id", "event_index"], keep="last").reset_index(drop=True)
    write_pass2_parquet(merged, out_path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    log.info("=" * 60)
    log.info("FULL PIPELINE RUN START")
    log.info("=" * 60)
    log.info("provider=%s pass1_model=%s pass2_model=%s", PROVIDER, PRIMARY_MODEL, PASS2_MODEL)

    if not paths.s02b_prefilter_results.exists():
        log.error("Missing %s — run notebook 02b first.", paths.s02b_prefilter_results)
        return 1

    articles_df = pd.read_parquet(paths.s02b_prefilter_results)
    log.info("input articles (post-prefilter): %d", len(articles_df))

    # Shared cache — scans the existing log so prior runs are zero-cost reused.
    cache = ResponseCache.from_log(paths.llm_calls_log)
    log.info("cache bootstrap: %d cached responses available", len(cache))

    # --- Stage 1: Pass-1 ------------------------------------------------- #
    t0 = time.time()
    pass1_df = run_pass1(articles_df, cache)
    log.info("pass1 stage elapsed: %.1fs", time.time() - t0)

    # --- Stage 2: filter ------------------------------------------------- #
    if pass1_df.empty:
        log.error("pass1 produced 0 rows — bailing.")
        return 1
    filtered = run_pass1_filter(pass1_df)

    # --- Stage 3: Pass-2 per type --------------------------------------- #
    cleaned_df = pd.read_parquet(paths.s02_cleaned_articles)
    for et in ("accident", "disaster", "crop_report", "crime"):
        t0 = time.time()
        run_pass2_for_type(et, filtered, cleaned_df, cache)
        log.info("pass2 %s stage elapsed: %.1fs", et, time.time() - t0)

    log.info("=" * 60)
    log.info("FULL PIPELINE RUN COMPLETE")
    log.info("  pass1 cache hits: %d / %d lookups", cache.stats.hits, cache.stats.lookups)
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
