"""Tests for ``newsintel_staging.llm.pass1_client``.

All tests use a fake Groq SDK — no real API calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.llm.cost_tracker import CostTracker
from newsintel_staging.llm.groq_client import GroqClient
from newsintel_staging.llm.pass1_client import Pass1Client
from newsintel_staging.schemas.article import CanonicalArticle


# --------------------------------------------------------------------------- #
# Fake Groq SDK
# --------------------------------------------------------------------------- #


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeUsage:
    def __init__(self, p: int, c: int) -> None:
        self.prompt_tokens = p
        self.completion_tokens = c
        self.total_tokens = p + c


class _FakeResponse:
    id = "groq-fake-1"

    def __init__(self, content: str, p: int = 100, c: int = 50) -> None:
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage(p, c)

    def model_dump(self, mode: str = "json") -> dict:
        return {
            "id": self.id,
            "choices": [{"message": {"content": self.choices[0].message.content}}],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            },
        }


class _FakeChatCompletions:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.contents:
            raise RuntimeError("test fake ran out of canned responses")
        return _FakeResponse(self.contents.pop(0))


class _FakeGroqSdk:
    def __init__(self, contents: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(contents))


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _article() -> CanonicalArticle:
    return CanonicalArticle(
        article_id="kaggle__test1",
        title="Three killed in Dhaka bus crash",
        body="Three were killed when a bus overturned on the Dhaka highway yesterday.",
        url="https://example.com/1",
        source="thedailystar",
        body_hash="0" * 32,
        word_count=12,
    )


@pytest.fixture()
def tracker(tmp_path: Path) -> CostTracker:
    return CostTracker(tmp_path / "llm_calls.jsonl")


def _make_client(contents: list[str], tracker: CostTracker | None) -> Pass1Client:
    sdk = _FakeGroqSdk(contents)
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    return Pass1Client(groq, tracker)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_classify_happy_path_logs_one_row(tracker: CostTracker) -> None:
    payload = {
        "article_id": "kaggle__test1",
        "no_event": False,
        "events": [
            {
                "event_type": "accident",
                "evidence_text": "Three were killed when a bus overturned on the Dhaka highway yesterday.",
                "evidence_field": "body",
                "confidence": 0.95,
            }
        ],
    }
    client = _make_client([json.dumps(payload)], tracker)

    result = client.classify(_article())

    assert result.no_event is False
    assert len(result.events) == 1
    assert result.events[0].event_type == "accident"
    assert result.events[0].confidence == 0.95
    # One JSONL row.
    lines = tracker.log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["pass"] == "pass1"
    assert row["article_id"] == "kaggle__test1"
    assert row["error"] is None
    assert row["prompt_tokens"] == 100
    assert row["est_cost_usd"] is not None


def test_classify_no_event_payload(tracker: CostTracker) -> None:
    payload = {"article_id": "kaggle__test1", "no_event": True, "events": []}
    client = _make_client([json.dumps(payload)], tracker)
    result = client.classify(_article())
    assert result.no_event is True
    assert result.events == []


def test_classify_repairs_mismatched_article_id(tracker: CostTracker) -> None:
    payload = {
        "article_id": "WRONG-ID",
        "no_event": True,
        "events": [],
    }
    client = _make_client([json.dumps(payload)], tracker)
    result = client.classify(_article())
    assert result.article_id == "kaggle__test1"  # repaired


def test_classify_invalid_json_logs_and_raises(tracker: CostTracker) -> None:
    client = _make_client(["this is not json"], tracker)
    with pytest.raises(LLMClientError, match="invalid JSON"):
        client.classify(_article())
    row = json.loads(tracker.log_path.read_text().strip())
    assert row["error"] is not None
    assert "JSONDecodeError" in row["error"]


def test_classify_schema_violation_logs_and_raises(tracker: CostTracker) -> None:
    # event_type='unknown' is not in {accident, disaster, crop_report, crime}.
    bad_payload = {
        "article_id": "kaggle__test1",
        "no_event": False,
        "events": [
            {
                "event_type": "unknown",
                "evidence_text": "something",
                "evidence_field": "body",
                "confidence": 0.5,
            }
        ],
    }
    client = _make_client([json.dumps(bad_payload)], tracker)
    with pytest.raises(LLMClientError, match="schema validation"):
        client.classify(_article())
    row = json.loads(tracker.log_path.read_text().strip())
    assert row["error"] is not None
    assert "ValidationError" in row["error"]


def test_classify_no_tracker_does_not_crash() -> None:
    payload = {"article_id": "kaggle__test1", "no_event": True, "events": []}
    client = _make_client([json.dumps(payload)], tracker=None)
    result = client.classify(_article())
    assert result.no_event is True


def test_classify_uses_json_schema_response_format(tracker: CostTracker) -> None:
    """Confirms we send response_format with the Pass1Output schema."""
    payload = {"article_id": "kaggle__test1", "no_event": True, "events": []}
    sdk = _FakeGroqSdk([json.dumps(payload)])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    client = Pass1Client(groq, tracker)
    client.classify(_article())
    call = sdk.chat.completions.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["name"] == "Pass1Output"
    assert call["model"] == "llama-3.3-70b-versatile"
    assert call["temperature"] == 0.0


# --------------------------------------------------------------------------- #
# Provider-agnostic: Pass1Client works with the Ollama backend too
# --------------------------------------------------------------------------- #


def test_classify_works_with_ollama_backend_and_logs_zero_cost(tracker: CostTracker) -> None:
    from newsintel_staging.llm.ollama_client import OllamaClient
    from newsintel_staging.tests.test_ollama_client import _FakeOllamaSdk

    payload = {
        "article_id": "kaggle__test1",
        "no_event": False,
        "events": [
            {
                "event_type": "accident",
                "evidence_text": "Three were killed when a bus overturned on the Dhaka highway yesterday.",
                "evidence_field": "body",
                "confidence": 0.8,
            }
        ],
    }
    sdk = _FakeOllamaSdk([json.dumps(payload)])
    llm = OllamaClient(model="qwen2.5:7b-instruct", sdk_client=sdk)
    client = Pass1Client(llm, tracker)

    result = client.classify(_article())

    assert result.no_event is False
    assert result.events[0].event_type == "accident"

    row = json.loads(tracker.log_path.read_text().strip())
    assert row["provider"] == "ollama"
    assert row["model"] == "qwen2.5:7b-instruct"
    assert row["est_cost_usd"] == 0.0  # local inference, zero-billed
    assert row["prompt_tokens"] == 120
    assert row["completion_tokens"] == 30
    # Sanity: Ollama call hit the fake SDK with the right shape.
    call = sdk.calls[0]
    assert call["model"] == "qwen2.5:7b-instruct"
    assert "format" in call
    assert call["format"]["title"] == "Pass1Output"  # the Pydantic-generated JSON schema
