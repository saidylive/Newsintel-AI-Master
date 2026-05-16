from app.db.session import SessionLocal
from app.services.extraction.job_service import ExtractionJobService
from app.workers.celery_app import celery_app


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
