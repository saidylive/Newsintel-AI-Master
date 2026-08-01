import math
import shutil
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import func, outerjoin, select
from sqlalchemy.orm import Session, selectinload

from app.api.auth_deps import require_admin
from app.db.session import get_db
from app.models import Article, NewsEvent
from app.models.event import EventEntity, EventEvidence
from app.models.pipeline_log import ArticlePipelineLog
from app.schemas.articles import (
    ArticleDetailResponse,
    ArticleImportRequest,
    ArticleImportSummary,
    ArticleListItem,
    ArticleListResponse,
    ArticleRead,
    UnifiedArticleImportSummary,
)
from app.services.article_import import ArticleImportService
from app.services.importers.article_import_service import import_articles

router = APIRouter(prefix="/articles", tags=["articles"])


@router.post("/import", response_model=UnifiedArticleImportSummary, dependencies=[Depends(require_admin)])
def import_article_file(
    request: ArticleImportRequest,
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    try:
        result = import_articles(request.file_path, request.file_type, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.__dict__


@router.post("/import-csv", response_model=ArticleImportSummary, dependencies=[Depends(require_admin)])
def import_csv(
    db: Annotated[Session, Depends(get_db)],
    file: UploadFile | None = File(default=None),
    file_path: str | None = Query(default=None),
) -> ArticleImportSummary:
    if not file and not file_path:
        raise HTTPException(status_code=400, detail="Provide either multipart file or file_path")

    path: str | Path
    temp_path: str | None = None
    if file:
        with NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
        path = temp_path
    else:
        path = Path(file_path or "")

    try:
        result = ArticleImportService(db).import_csv(path)
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)

    return ArticleImportSummary(**result.__dict__)


@router.get("/sources", response_model=list[str])
def list_sources(db: Annotated[Session, Depends(get_db)]) -> list[str]:
    """Return distinct non-null article sources, sorted alphabetically."""
    rows = db.scalars(
        select(Article.source)
        .where(Article.source.is_not(None))
        .distinct()
        .order_by(Article.source)
    ).all()
    return list(rows)


@router.get("/by-external/{external_id}")
def get_article_by_external(
    external_id: str, db: Annotated[Session, Depends(get_db)]
) -> dict:
    """Raw title/body for an article by its staging ``external_id``.

    Serves the event-detail drill-down (incident members reference articles by
    their staging id). Declared before ``/{article_id}`` — the two-segment path
    never collides with that int route.
    """
    article = db.scalar(
        select(Article).where(Article.external_id == external_id).limit(1)
    )
    if article is None:
        raise HTTPException(status_code=404, detail=f"Article not found: {external_id}")
    return {"article_id": external_id, "title": article.title, "body": article.body}


@router.get("", response_model=ArticleListResponse)
def list_articles(
    db: Annotated[Session, Depends(get_db)],
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=50, ge=1, le=100),
    source: str | None = Query(default=None),
    status: str | None = Query(default=None),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    q: str | None = Query(default=None),
) -> ArticleListResponse:
    # Subquery: count of news_events per article
    events_count_sq = (
        select(NewsEvent.article_id, func.count(NewsEvent.id).label("events_count"))
        .group_by(NewsEvent.article_id)
        .subquery()
    )

    # Base query with LEFT JOINs
    stmt = (
        select(
            Article,
            ArticlePipelineLog.status.label("pipeline_status"),
            ArticlePipelineLog.last_stage.label("pipeline_stage"),
            func.coalesce(events_count_sq.c.events_count, 0).label("events_count"),
        )
        .select_from(
            outerjoin(Article, ArticlePipelineLog, Article.id == ArticlePipelineLog.article_id)
            .outerjoin(events_count_sq, Article.id == events_count_sq.c.article_id)
        )
    )

    # Apply filters
    if source is not None:
        stmt = stmt.where(Article.source == source)
    if date_from is not None:
        stmt = stmt.where(Article.published_at >= date_from)
    if date_to is not None:
        stmt = stmt.where(Article.published_at <= date_to)
    if q is not None:
        stmt = stmt.where(Article.title.ilike(f"%{q}%"))
    if status == "unprocessed":
        stmt = stmt.where(ArticlePipelineLog.article_id.is_(None))
        stmt = stmt.where(events_count_sq.c.events_count.is_(None))
    elif status is not None:
        stmt = stmt.where(ArticlePipelineLog.status == status)

    # Count total rows
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = db.scalar(count_stmt) or 0

    # Paginate
    offset = (page - 1) * limit
    stmt = stmt.order_by(Article.id.desc()).offset(offset).limit(limit)

    rows = db.execute(stmt).all()

    items = [
        ArticleListItem(
            id=row.Article.id,
            external_id=row.Article.external_id,
            title=row.Article.title,
            source=row.Article.source,
            language=row.Article.language,
            published_at=row.Article.published_at,
            word_count=row.Article.word_count,
            created_at=row.Article.created_at,
            pipeline_status=row.pipeline_status if row.pipeline_status is not None else "unprocessed",
            pipeline_stage=row.pipeline_stage,
            events_count=row.events_count,
        )
        for row in rows
    ]

    pages = math.ceil(total / limit) if total > 0 else 1

    return ArticleListResponse(items=items, total=total, page=page, limit=limit, pages=pages)


@router.get("/{article_id}/detail", response_model=ArticleDetailResponse)
def get_article_detail(article_id: int, db: Annotated[Session, Depends(get_db)]) -> ArticleDetailResponse:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    pipeline_log = db.scalar(
        select(ArticlePipelineLog).where(ArticlePipelineLog.article_id == article_id)
    )
    events = list(
        db.scalars(
            select(NewsEvent)
            .where(NewsEvent.article_id == article_id)
            .order_by(NewsEvent.id)
            .options(selectinload(NewsEvent.entities), selectinload(NewsEvent.evidence))
        )
    )

    return ArticleDetailResponse(
        id=article.id,
        external_id=article.external_id,
        source=article.source,
        source_type=article.source_type,
        title=article.title,
        body=article.body,
        url=article.url,
        section=article.section,
        author=article.author,
        tags=article.tags,
        language=article.language,
        published_at=article.published_at,
        published_text=article.published_text,
        word_count=article.word_count,
        content_hash=article.content_hash,
        raw_payload=article.raw_payload,
        created_at=article.created_at,
        updated_at=article.updated_at,
        pipeline_log=pipeline_log,
        events=events,
    )


def _clear_article_pipeline(article_id: int, db: Session) -> None:
    from app.models.event import EventEntity, EventEvidence
    # Delete child rows before parent to satisfy FK constraints
    db.execute(EventEvidence.__table__.delete().where(EventEvidence.article_id == article_id))
    db.execute(EventEntity.__table__.delete().where(EventEntity.article_id == article_id))
    db.execute(NewsEvent.__table__.delete().where(NewsEvent.article_id == article_id))
    db.execute(ArticlePipelineLog.__table__.delete().where(ArticlePipelineLog.article_id == article_id))
    db.commit()


@router.post("/{article_id}/requeue", response_model=dict, dependencies=[Depends(require_admin)])
def requeue_article(article_id: int, db: Annotated[Session, Depends(get_db)]) -> dict:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    _clear_article_pipeline(article_id, db)

    from app.workers.tasks import process_article
    task = process_article.delay(article_id)

    return {
        "article_id": article_id,
        "task_id": str(task.id),
        "message": f"Article {article_id} has been requeued for processing.",
    }


@router.post("/{article_id}/process", response_model=dict, dependencies=[Depends(require_admin)])
def process_article_now(article_id: int, db: Annotated[Session, Depends(get_db)]) -> dict:
    """Run the full pipeline synchronously and return the result immediately."""
    import time
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    _clear_article_pipeline(article_id, db)

    from app.services.pipeline.article_pipeline import ArticlePipeline
    from app.services.pipeline.llm_clients import get_pass1_client, get_pass2_client
    from app.workers.tasks import _write_pipeline_log

    t0 = time.perf_counter()
    pipeline = ArticlePipeline(db=db, pass1_client=get_pass1_client(), pass2_client=get_pass2_client())
    result = pipeline.process(article)
    processing_ms = int((time.perf_counter() - t0) * 1000)
    _write_pipeline_log(db, result, processing_ms)

    return {**result.as_dict(), "processing_ms": processing_ms}


@router.get("/{article_id}", response_model=ArticleRead)
def get_article(article_id: int, db: Annotated[Session, Depends(get_db)]) -> Article:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")
    return article
