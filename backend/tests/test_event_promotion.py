from app.models import Article, EventExtractionJob, ExtractedEventStaging, NewsEvent
from app.services.extraction.fake_client import FakeExtractionClient
from app.services.extraction.promotion import EventPromotionService
from app.services.extraction.validation import EventValidationService


def test_event_promotion_creates_event_entities_and_evidence(db_session) -> None:
    article = Article(title="Bus crash", body="A bus crash injured people.", content_hash="abc")
    db_session.add(article)
    db_session.flush()
    job = EventExtractionJob(article_id=article.id)
    db_session.add(job)
    db_session.flush()

    extraction = FakeExtractionClient().extract_events(article)
    raw = extraction.model_dump(mode="json")
    validation = EventValidationService().validate_raw(raw)
    staging = ExtractedEventStaging(
        article_id=article.id,
        raw_output=raw,
        validation_status=validation.status,
        confidence=0.85,
        model_name="fake",
    )
    db_session.add(staging)
    db_session.flush()

    promoted = EventPromotionService(db_session).promote_staging(staging, job)

    assert len(promoted) == 1
    assert db_session.query(NewsEvent).count() == 1
    assert promoted[0].entities
    assert promoted[0].evidence
    assert job.status == "completed"
