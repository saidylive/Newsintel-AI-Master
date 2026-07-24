from dataclasses import dataclass
from datetime import UTC, datetime
import logging

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models import Article, EventExtractionJob, ExtractedEventStaging
from app.services.classification.keyword_prefilter import KeywordPrefilterService
from app.services.extraction.client import LLMExtractionClient
from app.services.extraction.factory import create_extraction_client
from app.services.extraction.promotion import EventPromotionService
from app.services.extraction.validation import EventValidationService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobCreateResult:
    created_count: int


@dataclass(frozen=True)
class BatchRunResult:
    requested_count: int
    processed_count: int


class ExtractionJobService:
    terminal_statuses = {"completed", "failed", "skipped", "needs_review"}

    def __init__(
        self,
        db: Session,
        extraction_client: LLMExtractionClient | None = None,
        prefilter: KeywordPrefilterService | None = None,
        validator: EventValidationService | None = None,
    ):
        self.db = db
        self.extraction_client = extraction_client
        self.prefilter = prefilter or KeywordPrefilterService()
        self.validator = validator or EventValidationService()
        self.settings = get_settings()

    def create_jobs_for_articles(self) -> JobCreateResult:
        stmt = select(Article).where(
            ~exists().where(EventExtractionJob.article_id == Article.id)
        )
        articles = self.db.scalars(stmt).all()
        logger.info("Creating extraction jobs for articles without jobs", extra={"count": len(articles)})
        for article in articles:
            self.db.add(EventExtractionJob(article_id=article.id))
        self.db.commit()
        logger.info("Created extraction jobs", extra={"created_count": len(articles)})
        return JobCreateResult(created_count=len(articles))

    def run_next_pending_job(self) -> EventExtractionJob | None:
        logger.info("Fetching next pending extraction job")
        job = self.db.scalar(
            select(EventExtractionJob)
            .where(EventExtractionJob.status == "pending")
            .order_by(EventExtractionJob.created_at.asc(), EventExtractionJob.id.asc())
            .limit(1)
        )
        if not job:
            logger.info("No pending extraction job found")
            return None
        logger.info("Running pending extraction job", extra={"job_id": job.id, "article_id": job.article_id})
        self.run_job(job)
        self.db.commit()
        logger.info("Finished extraction job", extra={"job_id": job.id, "status": job.status})
        return job

    def run_batch(self, limit: int) -> BatchRunResult:
        logger.info("Starting extraction job batch", extra={"limit": limit})
        processed = 0
        for _ in range(limit):
            job = self.run_next_pending_job()
            if not job:
                break
            processed += 1
        logger.info(
            "Finished extraction job batch",
            extra={"requested_count": limit, "processed_count": processed},
        )
        return BatchRunResult(requested_count=limit, processed_count=processed)

    def run_job(self, job: EventExtractionJob) -> EventExtractionJob:
        now = datetime.now(UTC)
        logger.info(
            "Marking extraction job processing",
            extra={"job_id": job.id, "article_id": job.article_id, "attempt": job.attempt_count + 1},
        )
        job.status = "processing"
        job.started_at = now
        job.attempt_count += 1
        job.error_message = None
        self.db.flush()

        article = self.db.get(Article, job.article_id)
        if article is None:
            logger.warning("Extraction job article not found", extra={"job_id": job.id})
            job.status = "failed"
            job.error_message = "Article not found"
            job.finished_at = datetime.now(UTC)
            return job

        prefilter_result = self.prefilter.classify(
            article.title,
            article.body,
            section=article.section,
            tags=article.tags,
        )
        logger.info(
            "Keyword prefilter completed",
            extra={
                "job_id": job.id,
                "article_id": article.id,
                "is_relevant": prefilter_result.is_relevant,
                "candidate_event_types": prefilter_result.candidate_event_types,
                "confidence": prefilter_result.confidence,
            },
        )
        if not prefilter_result.is_relevant:
            logger.info("Skipping irrelevant article", extra={"job_id": job.id, "article_id": article.id})
            job.status = "skipped"
            job.finished_at = datetime.now(UTC)
            return job

        try:
            logger.info(
                "Calling extraction client",
                extra={
                    "job_id": job.id,
                    "article_id": article.id,
                    "model_name": self.get_client().model_name,
                },
            )
            client = self.get_client()
            extraction = client.extract_events(article)
            raw_output = extraction.model_dump(mode="json")
            raw_response = client.raw_response_for_staging(extraction)
            validation = self.validator.validate_raw(
                raw_output,
                article_text=f"{article.title or ''}\n{article.body}",
                published_at=article.published_at,
            )
            if validation.result is not None:
                raw_output = validation.result.model_dump(mode="json")
            confidence = max((event.confidence for event in extraction.events), default=0.0)
            staging = ExtractedEventStaging(
                article_id=article.id,
                raw_output=raw_output,
                raw_response=raw_response,
                validation_status=validation.status,
                validation_errors=(
                    {"errors": validation.errors, "warnings": validation.warnings}
                    if validation.errors or validation.warnings
                    else None
                ),
                confidence=confidence,
                model_name=client.model_name,
            )
            self.db.add(staging)
            self.db.flush()
            logger.info(
                "Saved extraction output to staging",
                extra={
                    "job_id": job.id,
                    "article_id": article.id,
                    "staging_id": staging.id,
                    "validation_status": validation.status,
                },
            )

            job.model_name = client.model_name
            if validation.status == "invalid":
                logger.warning(
                    "Extraction output failed validation",
                    extra={"job_id": job.id, "staging_id": staging.id, "errors": validation.errors},
                )
                job.status = "failed"
                job.error_message = "; ".join(validation.errors)
            elif validation.status == "needs_review":
                logger.info(
                    "Extraction output needs review",
                    extra={"job_id": job.id, "staging_id": staging.id, "reasons": validation.errors},
                )
                job.status = "needs_review"
            else:
                logger.info("Promoting valid extraction output", extra={"job_id": job.id, "staging_id": staging.id})
                EventPromotionService(self.db).promote_staging(staging, job)
                logger.info("Promotion completed", extra={"job_id": job.id, "status": job.status})
        except Exception as exc:
            job.error_message = str(exc)
            job.status = (
                "pending"
                if job.attempt_count < self.settings.extraction_max_attempts
                else "failed"
            )
            logger.exception(
                "Extraction job failed",
                extra={
                    "job_id": job.id,
                    "article_id": job.article_id,
                    "attempt_count": job.attempt_count,
                    "next_status": job.status,
                },
            )
        finally:
            job.finished_at = datetime.now(UTC)
        return job

    def get_client(self) -> LLMExtractionClient:
        if self.extraction_client is None:
            self.extraction_client = self._default_client()
        return self.extraction_client

    def _default_client(self) -> LLMExtractionClient:
        # Pass the session so a runtime provider override from the admin panel
        # is honoured, falling back to the LLM_PROVIDER env default.
        return create_extraction_client(db=self.db)
