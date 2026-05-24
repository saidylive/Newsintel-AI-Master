"""Tests for ``newsintel_staging.llm.ollama_client`` — fake SDK only."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from newsintel_staging.llm.base import ChatResult, LLMClientError
from newsintel_staging.llm.ollama_client import OllamaClient


# --------------------------------------------------------------------------- #
# Fake Ollama SDK
# --------------------------------------------------------------------------- #


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeOllamaResponse:
    """Mimics enough of ``ollama.ChatResponse`` for our extractors."""

    def __init__(self, content: str, prompt_eval: int = 120, eval_count: int = 30) -> None:
        self.message = _FakeMessage(content)
        self.prompt_eval_count = prompt_eval
        self.eval_count = eval_count
        # done_reason, model, etc. are present on real responses but unused here.

    def model_dump(self, mode: str = "json") -> dict:
        return {
            "message": {"content": self.message.content},
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
        }


class _FakeOllamaSdk:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if not self.contents:
            raise RuntimeError("fake ran out of canned responses")
        return _FakeOllamaResponse(self.contents.pop(0))


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_ollama_client_happy_path_returns_chat_result() -> None:
    payload = {"article_id": "x", "no_event": True, "events": []}
    sdk = _FakeOllamaSdk([json.dumps(payload)])
    client = OllamaClient(model="qwen2.5:7b-instruct", sdk_client=sdk)

    result = client.chat_json(
        messages=[{"role": "user", "content": "hi"}],
        json_schema={"type": "object"},
        schema_name="Anything",
    )

    assert isinstance(result, ChatResult)
    assert result.model == "qwen2.5:7b-instruct"
    assert result.content == json.dumps(payload)
    assert result.response_id is None  # Ollama doesn't issue one
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 30
    assert result.total_tokens == 150
    assert result.latency_ms >= 0
    assert result.request_hash and len(result.request_hash) == 32


def test_ollama_client_passes_json_schema_to_format_argument() -> None:
    schema = {"type": "object", "required": ["foo"]}
    sdk = _FakeOllamaSdk([json.dumps({"foo": 1})])
    client = OllamaClient(model="qwen2.5:7b-instruct", sdk_client=sdk)
    client.chat_json(
        messages=[{"role": "user", "content": "x"}],
        json_schema=schema,
        schema_name="Foo",
    )
    call = sdk.calls[0]
    assert call["model"] == "qwen2.5:7b-instruct"
    assert call["format"] == schema  # passed to Ollama's `format=`
    assert call["options"]["temperature"] == 0.0


def test_ollama_client_provider_name() -> None:
    sdk = _FakeOllamaSdk([json.dumps({"a": 1})])
    client = OllamaClient(model="x", sdk_client=sdk)
    assert client.provider_name == "ollama"


def test_ollama_client_raises_when_no_content() -> None:
    class _NoContentResponse:
        message = SimpleNamespace(content=None)

        def model_dump(self, mode="json"):
            return {"message": {"content": None}}

    class _BadSdk:
        def chat(self, **kwargs):
            return _NoContentResponse()

    client = OllamaClient(model="x", sdk_client=_BadSdk())
    with pytest.raises(LLMClientError, match="did not include message.content"):
        client.chat_json(
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
            schema_name="X",
        )


def test_ollama_client_handles_missing_token_counts() -> None:
    class _NoUsageResp:
        message = SimpleNamespace(content='{"ok": true}')

        def model_dump(self, mode="json"):
            return {"message": {"content": '{"ok": true}'}}

    class _Sdk:
        def chat(self, **kwargs):
            return _NoUsageResp()

    client = OllamaClient(model="x", sdk_client=_Sdk())
    result = client.chat_json(
        messages=[{"role": "user", "content": "x"}],
        json_schema={"type": "object"},
        schema_name="X",
    )
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.total_tokens is None
