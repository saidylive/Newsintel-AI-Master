"""XLM-R pre-filter + Pass-1 routing + Pass-2 — local Mac runner.

Pipeline
--------
02_cleaned_articles (all 685k)
  ──► X1 XLM-R relevance filter  (P(event) ≥ RELEVANCE_THRESHOLD)
       ──► X2 XLM-R event-type   (per-type sigmoid confidence)
            ├── max prob ≥ BYPASS_THRESHOLD  → synthetic Pass1Output  (no LLM)
            └── max prob <  BYPASS_THRESHOLD → Pass-1 Ollama LLM
  ──► merge + save 03_pass1_results
  ──► Stage-04 filter
  ──► Pass-2 Ollama LLM (unchanged)

Usage
-----
    python scripts/run_xlmr_prefilter.py [--pass1-only] [--pass2-only] [--limit 500]

Requirements
------------
    torch (MPS on Apple Silicon), transformers ≥ 4.44
    Ollama running at http://localhost:11434
    data/distill/xlmr/relevance/ and data/distill/xlmr/eventtype/ present
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "staging"))

from _shared import setup  # noqa: E402

paths = setup()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402
from tqdm import tqdm  # noqa: E402

import ollama  # noqa: E402

from newsintel_staging.llm.cost_tracker import CostTracker  # noqa: E402
from newsintel_staging.llm.ollama_client import OllamaClient  # noqa: E402
from newsintel_staging.llm.pass1_client import Pass1Client  # noqa: E402
from newsintel_staging.llm.pass2_client import Pass2Client  # noqa: E402
from newsintel_staging.llm.response_cache import ResponseCache  # noqa: E402
from newsintel_staging.pipeline.pass1_runner import (  # noqa: E402
    _row_to_canonical,
    pass1_outputs_to_dataframe,
    write_pass1_parquet,
)
from newsintel_staging.pipeline.pass1_review import (  # noqa: E402
    filter_pass1_to_targets,
    write_pass1_filtered_parquet,
)
from newsintel_staging.pipeline.pass2_runner import (  # noqa: E402
    pass2_outputs_to_dataframe,
    write_pass2_parquet,
)
from newsintel_staging.schemas.pass1 import Pass1Event, Pass1Output  # noqa: E402

# --------------------------------------------------------------------------- #
# Config (edit here or set env vars)
# --------------------------------------------------------------------------- #

OLLAMA_HOST         = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL        = os.environ.get("STAGING_PASS1_MODEL", "qwen2.5:14b-instruct")
CONCURRENCY         = int(os.environ.get("STAGING_CONCURRENCY", "2"))   # Mac: 2-4
LLM_TIMEOUT_S       = float(os.environ.get("STAGING_LLM_TIMEOUT_S", "180"))
CHECKPOINT_EVERY    = int(os.environ.get("STAGING_CHECKPOINT_EVERY", "50"))

DISTILL_DIR         = REPO_ROOT / "data" / "distill"
XLMR_RELEVANCE_DIR  = DISTILL_DIR / "xlmr" / "relevance"
XLMR_EVENTTYPE_DIR  = DISTILL_DIR / "xlmr" / "eventtype"

# X1: articles with P(event) < this threshold → mark as no_event, skip LLM
RELEVANCE_THRESHOLD = float(os.environ.get("XLMR_RELEVANCE_THRESHOLD", "0.12"))
# X2: articles where max(type_prob) ≥ this → synthetic Pass1, skip Pass-1 LLM
BYPASS_THRESHOLD    = float(os.environ.get("XLMR_BYPASS_THRESHOLD", "0.85"))

# XLM-R inference batch size — MPS can handle 32 comfortably for xlm-r-base
XLMR_BATCH_SIZE     = int(os.environ.get("XLMR_BATCH_SIZE", "32"))
XLMR_MAX_LEN        = 256   # trained at 256; longer texts are truncated

TYPES = ["accident", "disaster", "crime"]  # crop_report not modelled by X2

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("xlmr_prefilter")

# --------------------------------------------------------------------------- #
# Device detection
# --------------------------------------------------------------------------- #


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- #
# XLM-R inference helpers
# --------------------------------------------------------------------------- #


def load_xlmr_relevance(device: str):
    log.info("Loading X1 relevance model from %s …", XLMR_RELEVANCE_DIR)
    tok   = AutoTokenizer.from_pretrained(str(XLMR_RELEVANCE_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(XLMR_RELEVANCE_DIR))
    model.eval().to(device)
    log.info("X1 loaded (device=%s, labels=%d)", device, model.config.num_labels)
    return tok, model


def load_xlmr_eventtype(device: str):
    log.info("Loading X2 eventtype model from %s …", XLMR_EVENTTYPE_DIR)
    tok   = AutoTokenizer.from_pretrained(str(XLMR_EVENTTYPE_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(XLMR_EVENTTYPE_DIR))
    model.eval().to(device)
    log.info("X2 loaded (device=%s, problem=%s)", device, model.config.problem_type)
    return tok, model


@torch.no_grad()
def predict_relevance(texts: list[str], tok, model, device: str) -> np.ndarray:
    """Return P(event) for each text, shape (N,)."""
    scores: list[float] = []
    for i in tqdm(range(0, len(texts), XLMR_BATCH_SIZE), desc="X1 relevance"):
        batch = texts[i : i + XLMR_BATCH_SIZE]
        enc   = tok(batch, truncation=True, max_length=XLMR_MAX_LEN,
                    padding=True, return_tensors="pt")
        enc   = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits            # (B, 2)
        probs  = torch.softmax(logits, dim=-1)[:, 1]  # P(label=event)
        scores.extend(probs.cpu().float().numpy().tolist())
    return np.array(scores, dtype=np.float32)


@torch.no_grad()
def predict_eventtype(texts: list[str], tok, model, device: str) -> np.ndarray:
    """Return sigmoid probabilities per type, shape (N, 3)."""
    all_probs: list[np.ndarray] = []
    for i in tqdm(range(0, len(texts), XLMR_BATCH_SIZE), desc="X2 eventtype"):
        batch = texts[i : i + XLMR_BATCH_SIZE]
        enc   = tok(batch, truncation=True, max_length=XLMR_MAX_LEN,
                    padding=True, return_tensors="pt")
        enc   = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits            # (B, 3)
        probs  = torch.sigmoid(logits)          # multi-label → sigmoid
        all_probs.append(probs.cpu().float().numpy())
    return np.vstack(all_probs) if all_probs else np.empty((0, 3), dtype=np.float32)


def make_bypass_pass1(article_id: str, type_probs: np.ndarray) -> Pass1Output:
    """Construct synthetic Pass1Output from X2 predictions (no LLM needed)."""
    events = [
        Pass1Event(
            event_type=typ,
            evidence_text=f"XLM-R X2 prediction (confidence={float(prob):.3f})",
            evidence_field="title",
            confidence=float(prob),
        )
        for typ, prob in zip(TYPES, type_probs)
        if prob >= BYPASS_THRESHOLD
    ]
    if not events:
        return Pass1Output(article_id=article_id, no_event=True, events=[])
    return Pass1Output(article_id=article_id, no_event=False, events=events)


# --------------------------------------------------------------------------- #
# Concurrent LLM runner (same pattern as run_pass1_pass2_full.py)
# --------------------------------------------------------------------------- #


def run_concurrent(rows, fn, workers, *, checkpoint_every=0, on_checkpoint=None):
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, r): r for r in rows}
        done = 0
        for fut in as_completed(futs):
            r = futs[fut]; done += 1
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                failures.append(SimpleNamespace(
                    article_id=getattr(r, "article_id", "?"),
                    error=str(e)[:140]))
            if on_checkpoint and checkpoint_every and done % checkpoint_every == 0:
                on_checkpoint(results, done)
    return results, failures


# --------------------------------------------------------------------------- #
# Main stages
# --------------------------------------------------------------------------- #


def stage_x1_x2(articles_df: pd.DataFrame, device: str, limit: int | None = None) -> tuple[
    list[Pass1Output],  # x1_reject_rows (no_event=True)
    list[Pass1Output],  # x2_bypass_rows (event=True, synthetic)
    pd.DataFrame,       # llm_input_df (low-confidence, needs LLM)
    list[str],          # llm_input_texts (aligned with llm_input_df)
]:
    """Run X1 relevance filter then X2 type routing on unseen articles."""
    # Skip articles already in Pass-1
    done_ids: set[str] = set()
    if paths.s03_pass1_results.exists():
        done_ids = set(pd.read_parquet(paths.s03_pass1_results)["article_id"])
        log.info("Resuming: %d already in Pass-1, skipping.", len(done_ids))

    unseen = articles_df[~articles_df["article_id"].isin(done_ids)].reset_index(drop=True)
    if unseen.empty:
        log.info("All articles already processed.")
        return [], [], pd.DataFrame(), []

    # Apply limit BEFORE X1 so --limit 100 processes only 100 articles end-to-end
    if limit is not None:
        unseen = unseen.iloc[:limit].reset_index(drop=True)
        log.info("--limit %d: processing first %d unseen articles.", limit, len(unseen))

    texts = (
        (unseen["title"].fillna("") + ". " + unseen["body"].fillna(""))
        .str.slice(0, 2000)
        .tolist()
    )

    # ── X1: relevance filter ─────────────────────────────────────────────────
    log.info("X1: scoring %d unseen articles …", len(unseen))
    x1_tok, x1_model = load_xlmr_relevance(device)
    rel_scores = predict_relevance(texts, x1_tok, x1_model, device)
    del x1_model  # free memory before X2

    mask_reject   = rel_scores < RELEVANCE_THRESHOLD
    mask_positive = ~mask_reject
    log.info(
        "X1: %d rejected (no_event), %d positives (%.1f%% positive rate)",
        mask_reject.sum(), mask_positive.sum(), 100 * mask_positive.mean(),
    )

    x1_reject_rows = [
        Pass1Output(article_id=aid, no_event=True, events=[])
        for aid in unseen[mask_reject]["article_id"]
    ]

    positive_df    = unseen[mask_positive].reset_index(drop=True)
    positive_texts = [texts[i] for i in mask_positive.nonzero()[0]]

    if positive_df.empty:
        return x1_reject_rows, [], pd.DataFrame(), []

    # ── X2: event-type routing ───────────────────────────────────────────────
    log.info("X2: classifying %d X1 positives …", len(positive_df))
    x2_tok, x2_model = load_xlmr_eventtype(device)
    type_probs = predict_eventtype(positive_texts, x2_tok, x2_model, device)
    del x2_model

    max_probs    = type_probs.max(axis=1)
    mask_bypass  = max_probs >= BYPASS_THRESHOLD
    mask_llm     = ~mask_bypass

    x2_bypass_rows = [
        make_bypass_pass1(positive_df.iloc[idx]["article_id"], type_probs[idx])
        for idx in mask_bypass.nonzero()[0]
    ]

    llm_input_df    = positive_df[mask_llm].reset_index(drop=True)
    llm_input_texts = [positive_texts[i] for i in mask_llm.nonzero()[0]]

    log.info(
        "X2: %d bypass (synthetic), %d → LLM (%.1f%% bypass rate)",
        len(x2_bypass_rows), len(llm_input_df), 100 * mask_bypass.mean(),
    )
    for i, t in enumerate(TYPES):
        n = int((type_probs[mask_bypass, i] >= BYPASS_THRESHOLD).sum())
        log.info("  %s: %d bypass", t, n)

    return x1_reject_rows, x2_bypass_rows, llm_input_df, llm_input_texts


def stage_pass1_llm(
    llm_input_df: pd.DataFrame,
    synthetic_rows: list[Pass1Output],
    p1_client: Pass1Client,
    limit: int | None = None,
) -> tuple[list[Pass1Output], list]:
    """Run Pass-1 LLM on low-confidence articles; checkpoint to parquet."""
    existing_ids: set[str] = set()
    p1_existing: pd.DataFrame | None = None
    if paths.s03_pass1_results.exists():
        p1_existing = pd.read_parquet(paths.s03_pass1_results)
        existing_ids = set(p1_existing["article_id"])

    llm_rows = [
        r for r in llm_input_df.itertuples(index=False)
        if getattr(r, "article_id") not in existing_ids
    ]
    if limit is not None:
        llm_rows = llm_rows[:limit]

    log.info("Pass-1 LLM: %d articles (+ %d synthetic, %d pre-existing).",
             len(llm_rows), len(synthetic_rows), len(existing_ids))

    def _checkpoint(res, done):
        _new = pass1_outputs_to_dataframe(res + synthetic_rows)
        _m   = (pd.concat([p1_existing, _new], ignore_index=True)
                if p1_existing is not None and not _new.empty
                else (p1_existing if p1_existing is not None else _new))
        _m   = _m.drop_duplicates(subset=["article_id"], keep="last").reset_index(drop=True)
        write_pass1_parquet(_m, paths.s03_pass1_results)
        log.info("  [checkpoint] %d LLM done → %d total saved", done, len(_m))

    if not llm_rows:
        log.info("Pass-1 LLM: nothing to send.")
        return [], []

    t0 = time.perf_counter()
    results, failures = run_concurrent(
        llm_rows,
        lambda r: p1_client.classify(_row_to_canonical(r)),
        workers=CONCURRENCY,
        checkpoint_every=CHECKPOINT_EVERY,
        on_checkpoint=_checkpoint,
    )
    dt = time.perf_counter() - t0
    log.info("Pass-1 LLM done: %d ok, %d failed in %.0fs (%.2f art/s)",
             len(results), len(failures), dt, len(llm_rows) / max(dt, 1))
    for f in failures[:5]:
        log.warning("  fail: %s :: %s", f.article_id, f.error[:100])

    return results, failures


def stage_save_pass1(
    llm_results: list[Pass1Output],
    synthetic_rows: list[Pass1Output],
) -> pd.DataFrame:
    """Merge synthetic + LLM results + existing into 03_pass1_results."""
    p1_existing: pd.DataFrame | None = None
    if paths.s03_pass1_results.exists():
        p1_existing = pd.read_parquet(paths.s03_pass1_results)

    new_rows = pass1_outputs_to_dataframe(list(llm_results) + synthetic_rows)
    if p1_existing is not None and not new_rows.empty:
        pass1_df = pd.concat([p1_existing, new_rows], ignore_index=True)
    elif p1_existing is not None:
        pass1_df = p1_existing
    else:
        pass1_df = new_rows

    pass1_df = pass1_df.drop_duplicates(subset=["article_id"], keep="last").reset_index(drop=True)
    write_pass1_parquet(pass1_df, paths.s03_pass1_results)
    log.info("Saved %d Pass-1 rows → %s", len(pass1_df), paths.s03_pass1_results)

    for col in ("has_accident", "has_disaster", "has_crime"):
        if col in pass1_df.columns:
            log.info("  %s: %d", col, int(pass1_df[col].sum()))

    return pass1_df


def stage_04(pass1_df: pd.DataFrame) -> pd.DataFrame:
    """Drop no_event rows, write 04_pass1_filtered.parquet."""
    filtered, rep = filter_pass1_to_targets(pass1_df)
    write_pass1_filtered_parquet(filtered, paths.s04_pass1_filtered)
    log.info(
        "Stage-04: %d in → %d kept (%d no_event dropped) → %s",
        rep.input_rows, rep.rows_kept_target_event, rep.rows_dropped_no_event,
        paths.s04_pass1_filtered.name,
    )
    log.info("  per-type: %s", rep.per_type_counts)
    return filtered


def stage_pass2(articles_df: pd.DataFrame, p2_client: Pass2Client, limit: int | None = None):
    """Extract structured events for each type (resume-safe)."""
    p1_source = (
        pd.read_parquet(paths.s04_pass1_filtered)
        if paths.s04_pass1_filtered.exists()
        else pd.read_parquet(paths.s03_pass1_results)
    )

    PASS2_CONFIGS = [
        ("accident",    paths.s05_pass2_accident,    "has_accident"),
        ("disaster",    paths.s06_pass2_disaster,    "has_disaster"),
        ("crop_report", paths.s07_pass2_crop_report, "has_crop_report"),
        ("crime",       paths.s07b_pass2_crime,      "has_crime"),
    ]

    for event_type, out_path, flag_col in PASS2_CONFIGS:
        log.info("Pass-2: %s", event_type)
        if flag_col not in p1_source.columns:
            log.info("  column %s not in Pass-1; skipping.", flag_col)
            continue

        ids  = set(p1_source[p1_source[flag_col]]["article_id"])
        ex   = pd.read_parquet(out_path) if out_path.exists() else None
        skip = set(ex["article_id"]) if ex is not None else set()
        if ex is not None:
            log.info("  resume: skipping %d already-extracted", len(skip))

        rows = [
            r for r in articles_df.itertuples(index=False)
            if getattr(r, "article_id") in ids and getattr(r, "article_id") not in skip
        ]
        if limit is not None:
            rows = rows[:limit]

        log.info("  flagged: %d  to extract now: %d", len(ids), len(rows))
        if not rows:
            log.info("  (nothing to do)")
            continue

        t0 = time.perf_counter()
        results, failures = run_concurrent(
            rows,
            lambda r, et=event_type: p2_client.extract(_row_to_canonical(r), et),
            workers=CONCURRENCY,
        )
        log.info("  extracted %d ok, %d failed in %.0fs",
                 len(results), len(failures), time.perf_counter() - t0)
        for f in failures[:3]:
            log.warning("    fail: %s :: %s", f.article_id, f.error[:90])

        new   = pass2_outputs_to_dataframe(results, event_type=event_type)
        merged = (new if ex is None
                  else pd.concat([ex, new], ignore_index=True) if not new.empty else ex)
        merged = merged.drop_duplicates(
            subset=["article_id", "event_index"], keep="last").reset_index(drop=True)
        write_pass2_parquet(merged, out_path)
        log.info("  saved %d rows (%d new) → %s", len(merged), len(new), out_path.name)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main():
    parser = argparse.ArgumentParser(description="XLM-R pre-filter + Pass-1/Pass-2 pipeline")
    parser.add_argument("--pass1-only", action="store_true", help="Run X1/X2/Pass-1, skip Pass-2")
    parser.add_argument("--pass2-only", action="store_true", help="Skip X1/X2/Pass-1, run Pass-2 only")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N unseen articles end-to-end (X1→X2→LLM). Useful for testing.")
    args = parser.parse_args()

    # Validate model dirs exist
    for xd in (XLMR_RELEVANCE_DIR, XLMR_EVENTTYPE_DIR):
        if not xd.exists():
            sys.exit(f"ERROR: XLM-R model not found at {xd}. Run colab_build_classifiers.ipynb first.")

    device = _pick_device()
    log.info("Device: %s | Ollama: %s | Model: %s | Concurrency: %d",
             device, OLLAMA_HOST, OLLAMA_MODEL, CONCURRENCY)
    log.info("Thresholds: relevance≥%.2f  bypass≥%.2f", RELEVANCE_THRESHOLD, BYPASS_THRESHOLD)

    # Load articles (prefer 02_cleaned → 02b → 01)
    for p in (paths.s02_cleaned_articles, paths.s02b_prefilter_results, paths.s01_canonical_articles):
        if p.exists():
            articles_df = pd.read_parquet(p)
            log.info("Loaded %d articles from %s", len(articles_df), p.name)
            break
    else:
        sys.exit(f"ERROR: No articles parquet found in {paths.staging}")

    # LLM clients
    _sdk       = ollama.Client(host=OLLAMA_HOST, timeout=LLM_TIMEOUT_S)
    llm_client = OllamaClient(model=OLLAMA_MODEL, sdk_client=_sdk)
    tracker    = CostTracker(paths.llm_calls_dir / "xlmr_run.jsonl")
    cache      = ResponseCache.from_log(paths.llm_calls_dir / "xlmr_run.jsonl")
    p1_client  = Pass1Client(llm_client, tracker, response_cache=cache)
    p2_client  = Pass2Client(llm_client, tracker, response_cache=cache)
    log.info("LLM cache: %d responses loaded", len(cache))

    if not args.pass2_only:
        # ── X1 + X2 routing ──────────────────────────────────────────────────
        x1_rejects, x2_bypass, llm_df, _llm_texts = stage_x1_x2(articles_df, device, limit=args.limit)

        # Routing summary
        log.info("Routing summary:")
        log.info("  X1 rejected (no_event): %7d", len(x1_rejects))
        log.info("  X2 bypass (synthetic):  %7d", len(x2_bypass))
        log.info("  → Pass-1 LLM:           %7d", len(llm_df))

        synthetic = x1_rejects + x2_bypass

        # ── Pass-1 LLM ───────────────────────────────────────────────────────
        llm_results, _ = stage_pass1_llm(llm_df, synthetic, p1_client, limit=args.limit)

        # ── Save + Stage 04 ──────────────────────────────────────────────────
        pass1_df = stage_save_pass1(llm_results, synthetic)
        stage_04(pass1_df)

    if not args.pass1_only:
        # ── Pass-2 ───────────────────────────────────────────────────────────
        stage_pass2(articles_df, p2_client, limit=args.limit)

    log.info("Done.")


if __name__ == "__main__":
    main()
