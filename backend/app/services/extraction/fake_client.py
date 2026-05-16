from typing import Any

from app.models import Article
from app.schemas.extraction import (
    ArticleEventExtractionResult,
    EventEntities,
    EventLocation,
    EventMetrics,
    ExtractedEvent,
)
from app.services.extraction.client import LLMExtractionClient


class FakeExtractionClient(LLMExtractionClient):
    model_name = "fake-extractor-v1"
    provider_name = "fake"

    def extract_events(self, article: Article | dict[str, Any]) -> ArticleEventExtractionResult:
        if isinstance(article, dict):
            article = Article(
                id=int(article.get("id") or article.get("article_id") or 0),
                title=article.get("title"),
                body=article.get("body") or "",
                content_hash="",
            )
        text = f"{article.title or ''} {article.body}".lower()
        if "irrelevant" in text or "sports" in text:
            result = ArticleEventExtractionResult(
                article_id=str(article.id),
                has_event=False,
                events=[],
                rejection_reason="No supported event found.",
            )
            self.last_raw_response = result.model_dump(mode="json")
            return result

        if "fire" in text or "আগুন" in text:
            event_type = "fire_disaster"
            metrics = EventMetrics(affected_count=5)
        elif "murder" in text or "arrest" in text or "হত্যা" in text:
            event_type = "crime"
            metrics = EventMetrics(arrest_count=1, victim_count=1)
        else:
            event_type = "road_accident"
            metrics = EventMetrics(death_count=1, injury_count=2, vehicle_count=1)

        event = ExtractedEvent(
            event_type=event_type,
            event_subtype=None,
            event_date=None,
            location=EventLocation(country="Bangladesh", district="Dhaka", location_text="Dhaka"),
            metrics=metrics,
            entities=EventEntities(locations=["Dhaka"]),
            summary=(article.title or article.body[:120]),
            evidence_sentences=[article.body.split(".")[0][:300]],
            confidence=0.85,
        )
        result = ArticleEventExtractionResult(article_id=str(article.id), has_event=True, events=[event])
        self.last_raw_response = result.model_dump(mode="json")
        return result
