"""Singleton LLM client factory for the background pipeline worker.

Clients are created once per Celery worker process and reused across tasks,
avoiding repeated model loading / connection setup.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings
from newsintel_staging.llm.cost_tracker import CostTracker
from newsintel_staging.llm.pass1_client import Pass1Client
from newsintel_staging.llm.pass2_client import Pass2Client

logger = logging.getLogger(__name__)

# Mirror the notebooks' log location so all LLM calls land in one file.
_LLM_LOG = (
    Path(__file__).parent.parent.parent.parent.parent / "data" / "llm_calls" / "llm_calls.jsonl"
)


def _build_chat_llm(settings):
    """Instantiate the raw chat-completion client from settings."""
    provider = settings.llm_provider
    if provider == "openrouter":
        from newsintel_staging.llm.openrouter_client import OpenRouterClient
        assert settings.openrouter_api_key, "OPENROUTER_API_KEY not set"
        return OpenRouterClient(
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model,
        )
    if provider == "groq":
        from newsintel_staging.llm.groq_client import GroqClient
        assert settings.groq_api_key, "GROQ_API_KEY not set"
        return GroqClient(api_key=settings.groq_api_key, model=settings.groq_model)
    if provider == "ollama":
        from newsintel_staging.llm.ollama_client import OllamaClient
        return OllamaClient(model=settings.ollama_model, host=settings.ollama_host)
    raise ValueError(f"Unknown llm_provider={provider!r}; choose openrouter/groq/ollama")


@lru_cache(maxsize=1)
def get_pass1_client() -> Pass1Client:
    settings = get_settings()
    llm = _build_chat_llm(settings)
    tracker = CostTracker(_LLM_LOG)
    logger.info("Pass1Client initialised: provider=%s model=%s", settings.llm_provider, getattr(llm, 'model', '?'))
    return Pass1Client(llm, tracker)


@lru_cache(maxsize=1)
def get_pass2_client() -> Pass2Client:
    settings = get_settings()
    llm = _build_chat_llm(settings)
    tracker = CostTracker(_LLM_LOG)
    logger.info("Pass2Client initialised: provider=%s model=%s", settings.llm_provider, getattr(llm, 'model', '?'))
    return Pass2Client(llm, tracker)
