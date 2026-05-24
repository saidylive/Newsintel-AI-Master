"""Stage 05-07b — drive Pass-2 extraction over a batch of articles for ONE type.

Notebook-facing helpers, mirror of ``pass1_runner``. Each Pass-2 notebook
(``05_pass2_accident``, ``06_pass2_disaster``, ``07_pass2_crop_report``,
``07b_pass2_crime``) is a thin driver:

>>> results, failures, report = run_pass2(
...     df_filtered, client, event_type="accident", limit=20, skip_ids=...,
... )
>>> df_out = pass2_outputs_to_dataframe(results, event_type="accident")
>>> write_pass2_parquet(df_out, paths.s05_pass2_accident)

Resume model: same as Pass-1 — pass ``skip_ids`` to bypass already-extracted
``article_id``s. The runner doesn't read/write parquet itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import pandas as pd
from pydantic import BaseModel

from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.llm.pass2_client import Pass2Client
from newsintel_staging.schemas.article import CanonicalArticle

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Pass2RunReport:
    requested: int
    skipped: int
    succeeded: int  # articles that returned a valid Pass2Output (events may be [])
    failed: int  # articles where the call/parsing/validation raised

    @property
    def attempted(self) -> int:
        return self.succeeded + self.failed


@dataclass(slots=True)
class Pass2Failure:
    article_id: str
    error: str


def run_pass2(
    articles_df: pd.DataFrame,
    client: Pass2Client,
    *,
    event_type: str,
    limit: int | None = None,
    skip_ids: Iterable[str] | None = None,
    progress: bool = True,
    checkpoint_every: int = 0,
    checkpoint_callback: Callable[[list[BaseModel], list[Pass2Failure], int], None] | None = None,
) -> tuple[list[BaseModel], list[Pass2Failure], Pass2RunReport]:
    """Run Pass-2 extraction for ONE event type over the supplied articles.

    Parameters
    ----------
    articles_df:
        Article rows (typically a Pass-1-filtered subset). Must have the
        ``CanonicalArticle`` columns.
    client:
        Configured ``Pass2Client``.
    event_type:
        One of {"accident", "disaster", "crop_report", "crime"}.
    limit:
        Stop after this many *attempted* calls. ``None`` means no limit.
    skip_ids:
        Article ids already extracted in a prior run.
    progress:
        Log a one-line update every 25 calls.
    """
    skip = set(skip_ids or ())
    results: list[BaseModel] = []
    failures: list[Pass2Failure] = []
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
            out = client.extract(article, event_type)
        except LLMClientError as exc:
            failures.append(Pass2Failure(article_id=article_id, error=str(exc)))
            logger.error("Pass-2 %s failed for %s: %s", event_type, article_id, exc)
        else:
            results.append(out)

        if progress and attempted % 25 == 0:
            logger.info(
                "Pass-2 %s progress: attempted=%d succeeded=%d failed=%d",
                event_type, attempted, len(results), len(failures),
            )

        if checkpoint_every and checkpoint_callback and attempted > 0 and attempted % checkpoint_every == 0:
            try:
                checkpoint_callback(results, failures, attempted)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pass-2 %s checkpoint_callback raised: %s", event_type, exc)

    # Final checkpoint so the caller always gets the last batch persisted.
    if checkpoint_callback:
        try:
            checkpoint_callback(results, failures, attempted)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pass-2 %s final checkpoint_callback raised: %s", event_type, exc)

    report = Pass2RunReport(
        requested=len(articles_df),
        skipped=skipped,
        succeeded=len(results),
        failed=len(failures),
    )
    return results, failures, report


def pass2_outputs_to_dataframe(
    outputs: list[BaseModel],
    *,
    event_type: str,
) -> pd.DataFrame:
    """Flatten Pass-2 outputs to parquet-ready DataFrame.

    Each row in the output is ONE event (an article with multiple events
    becomes multiple rows). Columns are:

    - article_id  (the source article)
    - event_index (0-based, per article)
    - event       (nested dict — the full per-type event model)
    - event_type  (echo of event_type for filterability)
    """
    if not outputs:
        return pd.DataFrame(columns=["article_id", "event_index", "event", "event_type"])

    rows: list[dict[str, Any]] = []
    for out in outputs:
        events = list(getattr(out, "events", []))
        for idx, ev in enumerate(events):
            rows.append(
                {
                    "article_id": out.article_id,
                    "event_index": idx,
                    "event": ev.model_dump(mode="json"),
                    "event_type": event_type,
                }
            )
    return pd.DataFrame(rows)


def write_pass2_parquet(df: pd.DataFrame, out_path) -> None:
    """Write Pass-2 events to parquet (overwrites)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d Pass-2 event rows to %s", len(df), out_path)


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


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
