from types import SimpleNamespace

from app.models import Article
from app.schemas.extraction import (
    ArticleEventExtractionResult,
    EventEntities,
    EventLocation,
    EventMetrics,
    ExtractedEvent,
)
from app.services.extraction import openai_client
from app.services.extraction.openai_client import OpenAIExtractionClient


class FakeParsedResponse:
    id = "resp_123"
    output_text = '{"article_id":"1","has_event":true,"events":[]}'

    def __init__(self, parsed: ArticleEventExtractionResult):
        self.output_parsed = parsed

    def model_dump(self, mode: str = "json") -> dict:
        return {"id": self.id, "output_text": self.output_text, "mode": mode}


class FakeResponses:
    def __init__(self, parsed: ArticleEventExtractionResult):
        self.parsed = parsed
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return FakeParsedResponse(self.parsed)


class FakeOpenAI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        event = ExtractedEvent(
            event_type="road_accident",
            location=EventLocation(country="Bangladesh", district="Dhaka"),
            metrics=EventMetrics(death_count=1),
            entities=EventEntities(),
            evidence_sentences=["One person was killed in a bus crash."],
            confidence=0.9,
        )
        parsed = ArticleEventExtractionResult(article_id="1", has_event=True, events=[event])
        self.responses = FakeResponses(parsed)


def test_openai_client_uses_pydantic_structured_output(monkeypatch) -> None:
    fake_instances: list[FakeOpenAI] = []

    def fake_openai(api_key: str) -> FakeOpenAI:
        instance = FakeOpenAI(api_key)
        fake_instances.append(instance)
        return instance

    monkeypatch.setattr(
        openai_client,
        "get_settings",
        lambda: SimpleNamespace(openai_api_key="test-key", openai_model="test-model"),
    )
    monkeypatch.setattr(openai_client, "OpenAI", fake_openai)

    client = OpenAIExtractionClient()
    result = client.extract_events(
        Article(id=1, title="Bus crash", body="One person was killed in a bus crash.", content_hash="x")
    )

    call = fake_instances[0].responses.calls[0]
    assert call["text_format"] is ArticleEventExtractionResult
    assert "Extract only explicit facts" in call["instructions"]
    assert result.has_event is True
    assert client.last_raw_response is not None
    assert client.last_raw_response["provider"] == "openai"
    assert client.last_raw_response["provider_response"]["id"] == "resp_123"
