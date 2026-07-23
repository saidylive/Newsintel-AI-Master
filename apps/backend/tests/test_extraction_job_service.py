from app.models import Article, EventExtractionJob, ExtractedEventStaging, NewsEvent
from app.schemas.extraction import (
    ArticleEventExtractionResult,
    EventEntities,
    EventLocation,
    EventMetrics,
    ExtractedEvent,
)
from app.services.extraction.client import LLMExtractionClient
from app.services.extraction.fake_client import FakeExtractionClient
from app.services.extraction.job_service import ExtractionJobService


class NeedsReviewClient(LLMExtractionClient):
    model_name = "needs-review-client"

    def extract_events(self, article: Article) -> ArticleEventExtractionResult:
        return ArticleEventExtractionResult(
            article_id=str(article.id),
            has_event=True,
            events=[
                ExtractedEvent(
                    event_type="unknown",
                    location=EventLocation(country="Bangladesh"),
                    metrics=EventMetrics(),
                    entities=EventEntities(),
                    summary="Unclear event.",
                    evidence_sentences=["An unclear incident was reported."],
                    confidence=0.4,
                )
            ],
        )


class FailingClient(LLMExtractionClient):
    model_name = "failing-client"

    def extract_events(self, article: Article) -> ArticleEventExtractionResult:
        raise RuntimeError("extractor unavailable")


def _add_article(db_session, title: str, body: str, content_hash: str = "hash") -> Article:
    article = Article(title=title, body=body, source="Daily", content_hash=content_hash)
    db_session.add(article)
    db_session.flush()
    return article


def _add_job(db_session, article: Article, attempt_count: int = 0) -> EventExtractionJob:
    job = EventExtractionJob(article_id=article.id, attempt_count=attempt_count)
    db_session.add(job)
    db_session.flush()
    return job


def test_create_jobs_for_articles_without_jobs(db_session) -> None:
    first = _add_article(db_session, "Bus crash", "A bus crash injured people.", "hash-1")
    _add_article(db_session, "Robbery", "Police arrested a robbery suspect.", "hash-2")
    _add_job(db_session, first)
    db_session.commit()

    result = ExtractionJobService(db_session, extraction_client=FakeExtractionClient()).create_jobs_for_articles()

    assert result.created_count == 1
    assert db_session.query(EventExtractionJob).count() == 2


def test_run_next_job_success_promotes_event(db_session) -> None:
    article = _add_article(db_session, "Bus crash", "A bus crash injured two people.")
    _add_job(db_session, article)
    db_session.commit()

    job = ExtractionJobService(db_session, extraction_client=FakeExtractionClient()).run_next_pending_job()

    assert job is not None
    assert job.status == "completed"
    assert job.attempt_count == 1
    staging = db_session.query(ExtractedEventStaging).one()
    assert staging.raw_response is not None
    assert staging.raw_response["has_event"] is True
    assert db_session.query(NewsEvent).count() == 1
    event = db_session.query(NewsEvent).one()
    assert event.entities
    assert event.evidence


def test_run_next_job_skips_irrelevant_article(db_session) -> None:
    article = _add_article(db_session, "Sports update", "The team won the final match.")
    _add_job(db_session, article)
    db_session.commit()

    job = ExtractionJobService(db_session, extraction_client=FakeExtractionClient()).run_next_pending_job()

    assert job is not None
    assert job.status == "skipped"
    assert job.attempt_count == 1
    assert db_session.query(ExtractedEventStaging).count() == 0
    assert db_session.query(NewsEvent).count() == 0


def test_run_next_job_marks_needs_review(db_session) -> None:
    article = _add_article(db_session, "Bus crash", "A bus crash injured two people.")
    _add_job(db_session, article)
    db_session.commit()

    job = ExtractionJobService(db_session, extraction_client=NeedsReviewClient()).run_next_pending_job()

    assert job is not None
    assert job.status == "needs_review"
    assert job.attempt_count == 1
    staging = db_session.query(ExtractedEventStaging).one()
    assert staging.validation_status == "needs_review"
    assert db_session.query(NewsEvent).count() == 0


def test_run_next_job_retries_failed_extraction(db_session) -> None:
    article = _add_article(db_session, "Bus crash", "A bus crash injured two people.")
    _add_job(db_session, article)
    db_session.commit()

    job = ExtractionJobService(db_session, extraction_client=FailingClient()).run_next_pending_job()

    assert job is not None
    assert job.status == "pending"
    assert job.attempt_count == 1
    assert job.error_message == "extractor unavailable"


def test_run_next_job_marks_failed_after_retry_limit(db_session) -> None:
    article = _add_article(db_session, "Bus crash", "A bus crash injured two people.")
    _add_job(db_session, article, attempt_count=2)
    db_session.commit()

    job = ExtractionJobService(db_session, extraction_client=FailingClient()).run_next_pending_job()

    assert job is not None
    assert job.status == "failed"
    assert job.attempt_count == 3
    assert job.error_message == "extractor unavailable"


def test_run_batch_respects_limit(db_session) -> None:
    first = _add_article(db_session, "Bus crash", "A bus crash injured two people.", "hash-1")
    second = _add_article(db_session, "Robbery", "Police arrested a robbery suspect.", "hash-2")
    _add_job(db_session, first)
    _add_job(db_session, second)
    db_session.commit()

    result = ExtractionJobService(db_session, extraction_client=FakeExtractionClient()).run_batch(limit=1)

    assert result.requested_count == 1
    assert result.processed_count == 1
    assert db_session.query(EventExtractionJob).filter_by(status="pending").count() == 1
