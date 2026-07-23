import pytest
from pydantic import ValidationError

from app.schemas.extraction import ArticleEventExtractionResult, EventMetrics


def test_extraction_schema_accepts_valid_event() -> None:
    result = ArticleEventExtractionResult.model_validate(
        {
            "article_id": "1",
            "has_event": True,
            "events": [
                {
                    "event_type": "road_accident",
                    "location": {"district": "Dhaka"},
                    "metrics": {"death_count": 1},
                    "entities": {},
                    "summary": "One person died in a crash.",
                    "evidence_sentences": ["One person died in a crash."],
                    "confidence": 0.8,
                }
            ],
        }
    )

    assert result.events[0].event_type == "road_accident"


def test_schema_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        EventMetrics(death_count=-1)


def test_schema_requires_events_when_has_event() -> None:
    with pytest.raises(ValidationError):
        ArticleEventExtractionResult(article_id="1", has_event=True, events=[])
