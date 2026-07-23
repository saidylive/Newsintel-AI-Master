from types import SimpleNamespace

import pytest

from app.models import Article
from app.services.extraction.client import LLMExtractionError
from app.services.extraction import ollama_client
from app.services.extraction.ollama_client import OllamaExtractionClient, SYSTEM_PROMPT


VALID_CONTENT = """
{
  "article_id": "1",
  "has_event": true,
  "events": [
    {
      "event_type": "road_accident",
      "event_subtype": null,
      "event_date": null,
      "location": {
        "country": "Bangladesh",
        "division": null,
        "district": "Dhaka",
        "upazila": null,
        "location_text": "Dhaka"
      },
      "metrics": {
        "death_count": 1,
        "injury_count": null,
        "arrest_count": null,
        "affected_count": null,
        "victim_count": null,
        "suspect_count": null,
        "vehicle_count": 1,
        "money_amount": null
      },
      "entities": {
        "persons": [],
        "organizations": [],
        "locations": ["Dhaka"],
        "vehicles": ["bus"],
        "weapons": []
      },
      "summary": "One person was killed in a bus crash.",
      "evidence_sentences": ["One person was killed in a bus crash."],
      "confidence": 0.88
    }
  ],
  "rejection_reason": null
}
"""


class FakeOllamaClient:
    def __init__(self, content: str):
        self.content = content
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"message": {"content": self.content}, "model": kwargs["model"]}


def test_ollama_client_returns_pydantic_result_from_mocked_response() -> None:
    fake_client = FakeOllamaClient(VALID_CONTENT)
    client = OllamaExtractionClient(client=fake_client, model_name="test-model")

    result = client.extract_events(
        Article(id=1, title="Bus crash", body="One person was killed in a bus crash.", content_hash="x")
    )

    call = fake_client.calls[0]
    assert call["model"] == "test-model"
    assert call["format"]["title"] == "ArticleEventExtractionResult"
    assert call["options"] == {"temperature": 0}
    assert call["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "Title: Bus crash" in call["messages"][1]["content"]
    assert result.has_event is True
    assert result.events[0].event_type == "road_accident"
    assert client.last_raw_response is not None
    assert client.last_raw_response["content"] == VALID_CONTENT


def test_ollama_client_accepts_article_dict() -> None:
    fake_client = FakeOllamaClient(VALID_CONTENT)
    client = OllamaExtractionClient(client=fake_client, model_name="test-model")

    result = client.extract_events({"id": 1, "title": "Bus crash", "body": "One person died."})

    assert result.article_id == "1"
    assert "Title: Bus crash" in fake_client.calls[0]["messages"][1]["content"]


def test_ollama_client_raises_clear_error_for_invalid_json() -> None:
    client = OllamaExtractionClient(client=FakeOllamaClient("not json"), model_name="test-model")

    with pytest.raises(LLMExtractionError, match="Ollama returned invalid JSON"):
        client.extract_events({"id": 1, "title": "Bus crash", "body": "One person died."})


def test_ollama_client_raises_clear_error_for_validation_failure() -> None:
    client = OllamaExtractionClient(
        client=FakeOllamaClient('{"article_id": "1", "has_event": true, "events": []}'),
        model_name="test-model",
    )

    with pytest.raises(LLMExtractionError, match="schema validation"):
        client.extract_events({"id": 1, "title": "Bus crash", "body": "One person died."})


def test_ollama_client_raises_clear_error_when_server_unreachable(monkeypatch) -> None:
    class UnreachableClient:
        def chat(self, **kwargs):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(
        ollama_client,
        "get_settings",
        lambda: SimpleNamespace(ollama_model="test-model", ollama_host="http://localhost:11434"),
    )
    client = OllamaExtractionClient(client=UnreachableClient())

    with pytest.raises(LLMExtractionError, match="Ollama extraction request failed"):
        client.extract_events({"id": 1, "title": "Bus crash", "body": "One person died."})
