import logging
import time

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.session import SessionLocal
from app.models.article import Article
from app.models.pipeline_log import ArticlePipelineLog
from app.services.extraction.job_service import ExtractionJobService
from app.services.pipeline.article_pipeline import ArticlePipeline, PipelineResult
from app.services.pipeline.llm_clients import get_pass1_client, get_pass2_client
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


def _last_stage(result: PipelineResult) -> str:
    if result.status == "filtered":
        return "prefilter"
    if result.status == "no_event":
        return "pass1"
    if result.status == "done":
        return "pass2"
    # error — infer from how far it got
    if result.pass1_event_types:
        return "pass2"
    if result.prefilter_types:
        return "pass1"
    return "prefilter"


def _write_pipeline_log(db, result: PipelineResult, processing_ms: int) -> None:
    row = {
        "article_id": result.article_id,
        "status": result.status,
        "last_stage": _last_stage(result),
        "prefilter_types": result.prefilter_types or [],
        "pass1_event_types": result.pass1_event_types or [],
        "events_saved": result.events_saved,
        "error_message": result.error,
        "processing_ms": processing_ms,
    }
    stmt = pg_insert(ArticlePipelineLog).values([row])
    stmt = stmt.on_conflict_do_update(
        constraint="uq_pipeline_log_article",
        set_={
            "status": stmt.excluded.status,
            "last_stage": stmt.excluded.last_stage,
            "prefilter_types": stmt.excluded.prefilter_types,
            "pass1_event_types": stmt.excluded.pass1_event_types,
            "events_saved": stmt.excluded.events_saved,
            "error_message": stmt.excluded.error_message,
            "processing_ms": stmt.excluded.processing_ms,
            "updated_at": sa.func.now(),
        },
    )
    db.execute(stmt)
    db.commit()


@celery_app.task(name="extraction.run_next")
def run_next_extraction_job() -> dict:
    db = SessionLocal()
    try:
        job = ExtractionJobService(db).run_next_pending_job()
        if not job:
            return {"job_id": None, "status": "empty"}
        return {"job_id": job.id, "status": job.status}
    finally:
        db.close()


@celery_app.task(name="extraction.run_batch")
def run_extraction_batch(limit: int = 10) -> dict:
    db = SessionLocal()
    try:
        result = ExtractionJobService(db).run_batch(limit)
        return {
            "requested_count": result.requested_count,
            "processed_count": result.processed_count,
        }
    finally:
        db.close()


# ── Pipeline tasks ─────────────────────────────────────────────────────────

@celery_app.task(name="pipeline.process_article", bind=True, max_retries=3, default_retry_delay=30)
def process_article(self, article_id: int) -> dict:
    """Run full pipeline (prefilter → Pass1 → Pass2 → DB) for one article.

    Always writes an ArticlePipelineLog entry so the article is never re-queued
    regardless of the outcome (filtered / no_event / done / error).
    Automatically retried up to 3 times on transient LLM errors.
    """
    db = SessionLocal()
    t0 = time.perf_counter()
    try:
        article = db.get(Article, article_id)
        if not article:
            logger.warning("pipeline.process_article: article %s not found", article_id)
            return {"article_id": article_id, "status": "not_found"}

        pipeline = ArticlePipeline(
            db=db,
            pass1_client=get_pass1_client(),
            pass2_client=get_pass2_client(),
        )
        result = pipeline.process(article)
        processing_ms = int((time.perf_counter() - t0) * 1000)

        # Retry transient LLM errors BEFORE writing the log so the article
        # stays in the queue until it either succeeds or exhausts retries.
        if result.status == "error" and result.error and self.request.retries < self.max_retries:
            raise self.retry(exc=RuntimeError(result.error))

        # Write audit log — marks article as processed regardless of outcome.
        _write_pipeline_log(db, result, processing_ms)

        return result.as_dict()

    except Exception as exc:
        logger.exception("pipeline.process_article %s failed", article_id)
        db.rollback()
        raise
    finally:
        db.close()


@celery_app.task(name="pipeline.process_batch")
def process_batch(limit: int = 100, unprocessed_only: bool = True) -> dict:
    """Enqueue up to `limit` articles for pipeline processing.

    With unprocessed_only=True (default), skips articles that already have
    news_events rows. Designed to be called by a scheduler (e.g. Celery Beat)
    to drain new articles as they arrive from the scraper.
    """
    from sqlalchemy import select
    from app.models.event import NewsEvent

    db = SessionLocal()
    try:
        if unprocessed_only:
            from app.models.pipeline_log import ArticlePipelineLog
            logged_ids = select(ArticlePipelineLog.article_id)
            event_ids = select(NewsEvent.article_id).distinct()
            stmt = (
                select(Article.id)
                .where(Article.id.not_in(logged_ids))
                .where(Article.id.not_in(event_ids))
                .limit(limit)
            )
        else:
            stmt = select(Article.id).limit(limit)

        ids = db.scalars(stmt).all()
        for article_id in ids:
            process_article.delay(article_id)

        logger.info("pipeline.process_batch: enqueued %d articles", len(ids))
        return {"enqueued": len(ids)}
    finally:
        db.close()
