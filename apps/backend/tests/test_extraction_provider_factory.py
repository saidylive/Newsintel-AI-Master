from types import SimpleNamespace

import pytest

from app.services.extraction import factory
from app.services.extraction.fake_client import FakeExtractionClient


class DummyClient:
    pass


def test_provider_factory_returns_fake(monkeypatch) -> None:
    monkeypatch.setattr(factory, "get_settings", lambda: SimpleNamespace(llm_provider="fake"))

    assert isinstance(factory.create_extraction_client(), FakeExtractionClient)


def test_provider_factory_returns_ollama(monkeypatch) -> None:
    monkeypatch.setattr(factory, "get_settings", lambda: SimpleNamespace(llm_provider="ollama"))
    monkeypatch.setattr(factory, "OllamaExtractionClient", DummyClient)

    assert isinstance(factory.create_extraction_client(), DummyClient)


def test_provider_factory_returns_openai(monkeypatch) -> None:
    monkeypatch.setattr(factory, "get_settings", lambda: SimpleNamespace(llm_provider="openai"))
    monkeypatch.setattr(factory, "OpenAIExtractionClient", DummyClient)

    assert isinstance(factory.create_extraction_client(), DummyClient)


def test_provider_factory_returns_groq(monkeypatch) -> None:
    monkeypatch.setattr(factory, "get_settings", lambda: SimpleNamespace(llm_provider="groq"))
    monkeypatch.setattr(factory, "GroqExtractionClient", DummyClient)

    assert isinstance(factory.create_extraction_client(), DummyClient)


def test_provider_factory_rejects_unknown_provider(monkeypatch) -> None:
    monkeypatch.setattr(factory, "get_settings", lambda: SimpleNamespace(llm_provider="unknown"))

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        factory.create_extraction_client()
