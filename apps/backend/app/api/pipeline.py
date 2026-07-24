"""Pipeline API — trigger and monitor the article processing pipeline."""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.api.auth_deps import require_admin
from app.api.deps import get_db
from app.core.config import get_settings
from app.models.article import Article
from app.models.event import NewsEvent
from app.models.pipeline_log import ArticlePipelineLog

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/pipeline", tags=["pipeline"])


# ── Response schemas ────────────────────────────────────────────────────────

class EnqueueResponse(BaseModel):
    article_id: int
    task_id: str
    message: str


class BatchEnqueueResponse(BaseModel):
    enqueued: int
    message: str


class PipelineStatusResponse(BaseModel):
    total_articles: int
    articles_with_events: int
    total_events: int
    events_by_type: dict[str, int]
    # Pipeline audit counts
    articles_logged: int           # ran through pipeline (any outcome)
    articles_unqueued: int         # never processed, not in events table
    by_pipeline_status: dict[str, int]  # filtered/no_event/done/error → count


class LLMModelInfo(BaseModel):
    provider: str
    model: str
    host: str | None = None   # only for ollama


class PipelineConfigResponse(BaseModel):
    pass1: LLMModelInfo
    pass2: LLMModelInfo  # same provider/model, different prompt role


# ── Endpoints ───────────────────────────────────────────────────────────────

@router.post("/process/{article_id}", response_model=EnqueueResponse, dependencies=[Depends(require_admin)])
def enqueue_article(
    article_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> EnqueueResponse:
    """Queue a single article for full pipeline processing (prefilter → Pass1 → Pass2)."""
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail=f"Article {article_id} not found")

    from app.workers.tasks import process_article
    task = process_article.delay(article_id)
    return EnqueueResponse(
        article_id=article_id,
        task_id=task.id,
        message=f"Article {article_id} queued for pipeline processing",
    )


@router.post("/process_batch", response_model=BatchEnqueueResponse, dependencies=[Depends(require_admin)])
def enqueue_batch(
    limit: int = 100,
    unprocessed_only: bool = True,
    db: Annotated[Session, Depends(get_db)] = None,
) -> BatchEnqueueResponse:
    """Queue up to `limit` articles. With unprocessed_only=true, skips articles that
    already have a pipeline log entry OR already have events (covers notebook imports)."""
    from app.workers.tasks import process_article

    if unprocessed_only:
        log_exists = (
            select(ArticlePipelineLog.article_id)
            .where(ArticlePipelineLog.article_id == Article.id)
            .correlate(Article)
            .exists()
        )
        event_exists = (
            select(NewsEvent.article_id)
            .where(NewsEvent.article_id == Article.id)
            .correlate(Article)
            .exists()
        )
        stmt = (
            select(Article.id)
            .where(~log_exists)
            .where(~event_exists)
            .limit(limit)
        )
    else:
        stmt = select(Article.id).limit(limit)

    ids = db.scalars(stmt).all()
    for article_id in ids:
        process_article.delay(article_id)

    return BatchEnqueueResponse(
        enqueued=len(ids),
        message=f"Queued {len(ids)} articles for pipeline processing",
    )


@router.get("/status", response_model=PipelineStatusResponse)
def get_pipeline_status(db: Annotated[Session, Depends(get_db)]) -> PipelineStatusResponse:
    """Overall pipeline processing stats."""
    total_articles = db.scalar(select(func.count()).select_from(Article)) or 0
    articles_with_events = db.scalar(
        select(func.count()).select_from(
            select(NewsEvent.article_id).distinct().subquery()
        )
    ) or 0
    total_events = db.scalar(select(func.count()).select_from(NewsEvent)) or 0

    events_by_type = {
        r.event_type: r.cnt
        for r in db.execute(
            select(NewsEvent.event_type, func.count().label("cnt"))
            .group_by(NewsEvent.event_type)
        ).all()
    }

    # Pipeline log counts
    articles_logged = db.scalar(select(func.count()).select_from(ArticlePipelineLog)) or 0

    by_status_rows = db.execute(
        select(ArticlePipelineLog.status, func.count().label("cnt"))
        .group_by(ArticlePipelineLog.status)
    ).all()
    by_pipeline_status = {r.status: r.cnt for r in by_status_rows}

    # Articles that have never been touched: no log AND no events
    # Use NOT EXISTS (index-friendly) instead of NOT IN to avoid full-table scan
    log_exists = (
        select(ArticlePipelineLog.article_id)
        .where(ArticlePipelineLog.article_id == Article.id)
        .correlate(Article)
        .exists()
    )
    event_exists = (
        select(NewsEvent.article_id)
        .where(NewsEvent.article_id == Article.id)
        .correlate(Article)
        .exists()
    )
    articles_unqueued = db.scalar(
        select(func.count())
        .select_from(Article)
        .where(~log_exists)
        .where(~event_exists)
    ) or 0

    return PipelineStatusResponse(
        total_articles=total_articles,
        articles_with_events=articles_with_events,
        total_events=total_events,
        events_by_type=events_by_type,
        articles_logged=articles_logged,
        articles_unqueued=articles_unqueued,
        by_pipeline_status=by_pipeline_status,
    )


@router.get("/config", response_model=PipelineConfigResponse)
def get_pipeline_config() -> PipelineConfigResponse:
    """Return the active LLM provider and model names for Pass1 and Pass2."""
    s = get_settings()
    provider = s.llm_provider

    model_map: dict[str, str] = {
        "openrouter": s.openrouter_model,
        "groq":       s.groq_model,
        "ollama":     s.ollama_model,
        "openai":     s.openai_model,
        "fake":       "fake (no LLM)",
    }
    model = model_map.get(provider, "unknown")
    host  = s.ollama_host if provider == "ollama" else None

    info = LLMModelInfo(provider=provider, model=model, host=host)
    # Both passes share the same underlying LLM; the prompt differs per pass.
    return PipelineConfigResponse(pass1=info, pass2=info)


class CancelResponse(BaseModel):
    tasks_purged: int
    message: str


class ResetResponse(BaseModel):
    events_deleted: int
    message: str


@router.post("/cancel", response_model=CancelResponse, dependencies=[Depends(require_admin)])
def cancel_pipeline() -> CancelResponse:
    """Purge all pending Celery tasks without touching stored events."""
    from app.workers.celery_app import celery_app

    purged = celery_app.control.purge()
    return CancelResponse(
        tasks_purged=purged,
        message=f"Celery queue purged — {purged} task(s) revoked",
    )


@router.post("/reset", response_model=ResetResponse, dependencies=[Depends(require_admin)])
def reset_events(db: Annotated[Session, Depends(get_db)]) -> ResetResponse:
    """Truncate news_events (and related tables) — does not touch Celery."""
    events_deleted = db.scalar(select(func.count()).select_from(NewsEvent)) or 0
    db.execute(text("TRUNCATE TABLE event_evidence, event_entities, news_events RESTART IDENTITY CASCADE"))
    db.commit()
    return ResetResponse(
        events_deleted=events_deleted,
        message=f"Deleted {events_deleted} event(s) from the database",
    )


@router.get("/status/{article_id}")
def get_article_pipeline_status(
    article_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    """Check pipeline status for a specific article."""
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail=f"Article {article_id} not found")

    events = db.scalars(
        select(NewsEvent).where(NewsEvent.article_id == article_id)
    ).all()

    return {
        "article_id": article_id,
        "has_events": len(events) > 0,
        "event_count": len(events),
        "event_types": list({e.event_type for e in events}),
        "events": [
            {
                "id": e.id,
                "event_type": e.event_type,
                "event_subtype": e.event_subtype,
                "location_text": e.location_text,
                "summary": e.summary,
                "confidence": float(e.confidence) if e.confidence else None,
            }
            for e in events
        ],
    }
