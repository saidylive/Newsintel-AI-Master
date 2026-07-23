import json
from types import SimpleNamespace

import pytest

from app.models import Article
from app.services.extraction import groq_client
from app.services.extraction.client import LLMExtractionError
from app.services.extraction.groq_client import GroqExtractionClient


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeMessage(content)


class FakeChatResponse:
    id = "groq-resp-1"

    def __init__(self, content: str) -> None:
        self.choices = [FakeChoice(content)]
        self.model = "fake-groq-model"

    def model_dump(self, mode: str = "json") -> dict:
        return {
            "id": self.id,
            "model": self.model,
            "choices": [{"message": {"content": self.choices[0].message.content}}],
            "mode": mode,
        }


class FakeChatCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeChatResponse(self.content)


class FakeGroqClient:
    def __init__(self, content: str) -> None:
        self.chat = SimpleNamespace(completions=FakeChatCompletions(content))


def _english_article() -> Article:
    return Article(
        id=42,
        title="Bus crash on highway",
        body="One person was killed and two injured in a bus crash in Dhaka.",
        content_hash="hash-en",
        language="en",
    )


def _bengali_article() -> Article:
    return Article(
        id=43,
        title="ঢাকায় বাস দুর্ঘটনা",
        body="ঢাকায় একটি বাস দুর্ঘটনায় একজন নিহত হয়েছেন।",
        content_hash="hash-bn",
        language="bn",
    )


def test_groq_client_parses_valid_json_response() -> None:
    payload = {
        "article_id": "42",
        "has_event": True,
        "events": [
            {
                "event_type": "road_accident",
                "location": {"country": "Bangladesh", "district": "Dhaka"},
                "metrics": {"death_count": 1, "injury_count": 2},
                "entities": {},
                "evidence_sentences": [
                    "One person was killed and two injured in a bus crash in Dhaka."
                ],
                "confidence": 0.9,
            }
        ],
    }
    fake = FakeGroqClient(json.dumps(payload))
    client = GroqExtractionClient(client=fake, model_name="fake-groq-model")

    result = client.extract_events(_english_article())

    call = fake.chat.completions.calls[0]
    assert call["model"] == "fake-groq-model"
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["name"] == "ArticleEventExtractionResult"
    assert call["temperature"] == 0
    assert "Extract only explicit facts" in call["messages"][0]["content"]
    assert result.has_event is True
    assert result.events[0].event_type == "road_accident"
    assert client.last_raw_response is not None
    assert client.last_raw_response["provider"] == "groq"
    assert client.last_raw_response["model"] == "fake-groq-model"
    assert client.last_raw_response["parsed_output"]["article_id"] == "42"


def test_groq_client_uses_bengali_system_prompt_for_bengali_article() -> None:
    payload = {"article_id": "43", "has_event": False, "events": []}
    fake = FakeGroqClient(json.dumps(payload))
    client = GroqExtractionClient(client=fake, model_name="fake-groq-model")

    client.extract_events(_bengali_article())

    system_prompt = fake.chat.completions.calls[0]["messages"][0]["content"]
    assert "টার্গেট event_type" in system_prompt


def test_groq_client_raises_on_invalid_json() -> None:
    fake = FakeGroqClient("not-json")
    client = GroqExtractionClient(client=fake, model_name="fake-groq-model")

    with pytest.raises(LLMExtractionError, match="invalid JSON"):
        client.extract_events(_english_article())


def test_groq_client_raises_when_api_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        groq_client,
        "get_settings",
        lambda: SimpleNamespace(
            groq_api_key=None,
            groq_model="fake-groq-model",
        ),
    )

    with pytest.raises(LLMExtractionError, match="GROQ_API_KEY"):
        GroqExtractionClient()
