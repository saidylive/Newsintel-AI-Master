from app.models import Article
from app.services.extraction.fake_client import FakeExtractionClient


def test_fake_extraction_client_returns_event() -> None:
    article = Article(id=1, title="Bus crash", body="A bus crash injured two people.", content_hash="x")

    result = FakeExtractionClient().extract_events(article)

    assert result.has_event
    assert result.events[0].event_type == "road_accident"
    assert result.events[0].confidence >= 0.5
