"""Stage 03 — drive Pass-1 classification over a batch of canonical articles.

Notebook-facing helpers. The notebook is the thin driver:

>>> results, errors = run_pass1(df_articles, client, limit=50, skip_ids=...)
>>> df_out = pass1_outputs_to_dataframe(results)
>>> write_pass1_parquet(df_out, paths.s03_pass1_results)

Idempotency / resume
--------------------

The runner accepts ``skip_ids`` so a notebook re-run can re-load the
existing ``03_pass1_results.parquet``, skip already-classified rows, and
only call the LLM for new ones. The runner itself does NOT read or write
parquet — that's the notebook's job.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterable

import pandas as pd

from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.llm.pass1_client import Pass1Client
from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.pass1 import Pass1Output

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Pass1RunReport:
    """What happened on one ``run_pass1`` call."""

    requested: int
    skipped: int
    succeeded: int
    failed: int

    @property
    def attempted(self) -> int:
        return self.succeeded + self.failed


@dataclass(slots=True)
class Pass1Failure:
    article_id: str
    error: str


def run_pass1(
    articles_df: pd.DataFrame,
    client: Pass1Client,
    *,
    limit: int | None = None,
    skip_ids: Iterable[str] | None = None,
    progress: bool = True,
    checkpoint_every: int = 0,
    checkpoint_callback: Callable[[list[Pass1Output], list[Pass1Failure], int], None] | None = None,
) -> tuple[list[Pass1Output], list[Pass1Failure], Pass1RunReport]:
    """Classify rows of ``articles_df`` with ``client``.

    Parameters
    ----------
    articles_df:
        DataFrame from ``02_cleaned_articles.parquet`` (or 01 for a dry run).
        Must have columns matching :class:`CanonicalArticle`.
    client:
        A configured :class:`Pass1Client`.
    limit:
        Stop after this many *attempted* calls. ``None`` means no limit.
        Useful for dry runs.
    skip_ids:
        Article ids to leave untouched (already classified). Counted in
        ``skipped``, not ``requested``.
    progress:
        If True, prints a one-line progress update every 25 articles.
    checkpoint_every:
        If > 0, call ``checkpoint_callback`` every N *attempted* articles
        so the driver can flush partial results to disk. Set to 0 (default)
        to disable mid-run checkpointing.
    checkpoint_callback:
        Receives ``(results_so_far, failures_so_far, attempted)``. Called
        after every ``checkpoint_every`` attempts and once at the very end.
        Use this to persist partial parquet so a mid-run crash only loses
        ≤ N classifications.

    Returns
    -------
    results : list[Pass1Output]
        Successfully classified articles, in input order.
    failures : list[Pass1Failure]
        Articles that errored, with the error text.
    report : Pass1RunReport
        Summary counts.
    """
    skip = set(skip_ids or ())
    results: list[Pass1Output] = []
    failures: list[Pass1Failure] = []
    attempted = 0
    skipped = 0

    for raw in articles_df.itertuples(index=False):
        article_id = getattr(raw, "article_id")
        if article_id in skip:
            skipped += 1
            continue
        if limit is not None and attempted >= limit:
            break

        article = _row_to_canonical(raw)
        attempted += 1
        try:
            out = client.classify(article)
        except LLMClientError as exc:
            failures.append(Pass1Failure(article_id=article_id, error=str(exc)))
            logger.error("Pass-1 failed for %s: %s", article_id, exc)
        else:
            results.append(out)

        if progress and attempted % 25 == 0:
            logger.info(
                "Pass-1 progress: attempted=%d succeeded=%d failed=%d",
                attempted, len(results), len(failures),
            )

        if checkpoint_every and checkpoint_callback and attempted > 0 and attempted % checkpoint_every == 0:
            try:
                checkpoint_callback(results, failures, attempted)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pass-1 checkpoint_callback raised: %s", exc)

    # Final checkpoint so the caller always gets the last batch persisted.
    if checkpoint_callback:
        try:
            checkpoint_callback(results, failures, attempted)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pass-1 final checkpoint_callback raised: %s", exc)

    report = Pass1RunReport(
        requested=len(articles_df),
        skipped=skipped,
        succeeded=len(results),
        failed=len(failures),
    )
    return results, failures, report


def pass1_outputs_to_dataframe(outputs: list[Pass1Output]) -> pd.DataFrame:
    """Serialize Pass1Output models to a parquet-ready DataFrame.

    Schema (one row per article):
    - article_id   : str
    - no_event     : bool
    - events       : list[dict]   (kept as a nested column)
    - event_types  : list[str]    (derived; speeds up filtering in nb 04)
    - has_accident : bool         (derived)
    - has_disaster : bool         (derived)
    - has_crop_report : bool      (derived)
    - has_crime    : bool         (derived)
    - top_confidence : float | None
    """
    if not outputs:
        return pd.DataFrame(
            columns=[
                "article_id",
                "no_event",
                "events",
                "event_types",
                "has_accident",
                "has_disaster",
                "has_crop_report",
                "has_crime",
                "top_confidence",
            ]
        )

    rows: list[dict] = []
    for o in outputs:
        events = [e.model_dump(mode="json") for e in o.events]
        types = sorted({str(e["event_type"]) for e in events})
        top_conf = max((float(e["confidence"]) for e in events), default=None)
        rows.append(
            {
                "article_id": o.article_id,
                "no_event": o.no_event,
                "events": events,
                "event_types": types,
                "has_accident": "accident" in types,
                "has_disaster": "disaster" in types,
                "has_crop_report": "crop_report" in types,
                "has_crime": "crime" in types,
                "top_confidence": top_conf,
            }
        )
    return pd.DataFrame(rows)


def write_pass1_parquet(df: pd.DataFrame, out_path) -> None:
    """Write Pass1 results to parquet (overwrites)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d Pass-1 rows to %s", len(df), out_path)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _row_to_canonical(row) -> CanonicalArticle:
    """Build a CanonicalArticle from an itertuples row."""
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
