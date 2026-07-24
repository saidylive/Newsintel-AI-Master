from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth_deps import require_admin
from app.db.session import get_db
from app.models import Article, EventExtractionJob, ExtractedEventStaging
from app.services.extraction.client import LLMExtractionError
from app.services.extraction.groq_client import GroqExtractionClient
from app.services.extraction.job_service import ExtractionJobService
from app.services.extraction.ollama_client import OllamaExtractionClient
from app.services.extraction.validation import EventValidationService

router = APIRouter(prefix="/extraction", tags=["extraction"],
                   dependencies=[Depends(require_admin)])


@router.post("/jobs/create")
def create_jobs(db: Annotated[Session, Depends(get_db)]) -> dict:
    result = ExtractionJobService(db).create_jobs_for_articles()
    return {"created_count": result.created_count}


@router.post("/jobs/run-next")
def run_next_job(db: Annotated[Session, Depends(get_db)]) -> dict:
    job = ExtractionJobService(db).run_next_pending_job()
    if not job:
        return {"job": None}
    return {"job_id": job.id, "status": job.status, "error_message": job.error_message}


@router.post("/jobs/run-batch")
def run_batch(
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=10, ge=1, le=100),
) -> dict:
    result = ExtractionJobService(db).run_batch(limit)
    return {"requested_count": result.requested_count, "processed_count": result.processed_count}


@router.post("/test/{article_id}")
def test_extract_article(article_id: int, db: Annotated[Session, Depends(get_db)]) -> dict:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    service = ExtractionJobService(db)
    prefilter_result = service.prefilter.classify(article.title, article.body)
    if not prefilter_result.is_relevant:
        return {
            "article_id": article.id,
            "prefilter": prefilter_result.__dict__,
            "has_event": False,
            "skipped": True,
            "rejection_reason": "Keyword prefilter marked article irrelevant.",
        }

    try:
        client = service.get_client()
        extraction = client.extract_events(article)
    except LLMExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    raw_output = extraction.model_dump(mode="json")
    validation = EventValidationService().validate_raw(raw_output)
    return {
        "article_id": article.id,
        "provider": client.provider_name,
        "model_name": client.model_name,
        "prefilter": prefilter_result.__dict__,
        "validation_status": validation.status,
        "validation_errors": validation.errors,
        "result": raw_output,
        "raw_response": client.raw_response_for_staging(extraction),
    }


@router.post("/test-ollama/{article_id}")
def test_ollama_extract_article(article_id: int, db: Annotated[Session, Depends(get_db)]) -> dict:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    try:
        client = OllamaExtractionClient()
        extraction = client.extract_events(article)
    except LLMExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    raw_output = extraction.model_dump(mode="json")
    validation = EventValidationService().validate_raw(raw_output)
    return {
        "article_id": article.id,
        "provider": client.provider_name,
        "model_name": client.model_name,
        "validation_status": validation.status,
        "validation_errors": validation.errors,
        "result": raw_output,
        "raw_response": client.raw_response_for_staging(extraction),
    }


@router.post("/test-groq/{article_id}")
def test_groq_extract_article(article_id: int, db: Annotated[Session, Depends(get_db)]) -> dict:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    try:
        client = GroqExtractionClient()
        extraction = client.extract_events(article)
    except LLMExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    raw_output = extraction.model_dump(mode="json")
    validation = EventValidationService().validate_raw(raw_output)
    return {
        "article_id": article.id,
        "provider": client.provider_name,
        "model_name": client.model_name,
        "validation_status": validation.status,
        "validation_errors": validation.errors,
        "result": raw_output,
        "raw_response": client.raw_response_for_staging(extraction),
    }


@router.get("/jobs")
def list_jobs(
    db: Annotated[Session, Depends(get_db)],
    status: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[dict]:
    stmt = select(EventExtractionJob).order_by(EventExtractionJob.id.desc()).offset(offset).limit(limit)
    if status:
        stmt = stmt.where(EventExtractionJob.status == status)
    jobs = db.scalars(stmt).all()
    return [
        {
            "id": job.id,
            "article_id": job.article_id,
            "status": job.status,
            "attempt_count": job.attempt_count,
            "error_message": job.error_message,
            "model_name": job.model_name,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "created_at": job.created_at,
        }
        for job in jobs
    ]


@router.get("/staging/{staging_id}")
def get_staging(staging_id: int, db: Annotated[Session, Depends(get_db)]) -> dict:
    staging = db.get(ExtractedEventStaging, staging_id)
    if not staging:
        raise HTTPException(status_code=404, detail="Staging output not found")
    return {
        "id": staging.id,
        "article_id": staging.article_id,
        "raw_output": staging.raw_output,
        "raw_response": staging.raw_response,
        "validation_status": staging.validation_status,
        "validation_errors": staging.validation_errors,
        "confidence": staging.confidence,
        "model_name": staging.model_name,
        "created_at": staging.created_at,
    }
