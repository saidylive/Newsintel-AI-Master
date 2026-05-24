"""Base types for the LLM client layer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


class LLMClientError(RuntimeError):
    """Raised when an LLM call fails after retries or returns invalid data."""


def compute_request_hash(model: str, messages: list[dict[str, Any]]) -> str:
    """Stable MD5 hash of ``(model, messages)`` for response caching + cost-log dedup.

    Same algorithm used by every provider-specific client. Centralizing it here
    lets the response cache compute the hash without calling the LLM first.
    """
    payload = json.dumps({"model": model, "messages": messages}, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class ChatResult:
    """Provider-neutral return value from a JSON-schema chat completion.

    Both :class:`~newsintel_staging.llm.groq_client.GroqClient` and
    :class:`~newsintel_staging.llm.ollama_client.OllamaClient` return this
    so callers (``Pass1Client`` / ``Pass2Client``) can stay provider-agnostic.

    Fields
    ------
    content:
        Raw JSON string the model returned. The caller validates it against
        the supplied Pydantic schema.
    response_id:
        Provider response id when available (Groq has one; Ollama does not).
    model:
        Echo of the model name that handled the request.
    prompt_tokens / completion_tokens / total_tokens:
        Token counts when the provider reports them. Ollama exposes
        ``prompt_eval_count`` / ``eval_count`` which we map here.
    latency_ms:
        Wall-clock duration of the underlying SDK call.
    request_hash:
        Stable ``md5(model + messages)`` so re-runs can dedup at analysis time.
    raw_response:
        Full serialized provider response for debugging.
    """

    content: str
    response_id: str | None
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: int
    request_hash: str
    raw_response: dict | None


class LLMChatClient(Protocol):
    """Structural protocol every provider-specific chat client satisfies."""

    provider_name: str
    model: str

    def chat_json(
        self,
        *,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        schema_name: str,
        temperature: float = 0.0,
    ) -> ChatResult:
        ...


@dataclass(slots=True)
class LLMCall:
    """One record per LLM call, persisted to ``data/llm_calls/llm_calls.jsonl``.

    Notes
    -----
    - ``request_hash`` is ``md5(model + system_prompt + user_prompt)`` so a
      future re-run can detect identical calls.
    - ``est_cost_usd`` is computed by :class:`CostTracker` using the per-model
      rate table — clients only fill in token counts.
    - ``error`` is set instead of ``response_id`` when the call failed; both
      can be present if the call eventually succeeded after retries.
    """

    timestamp: str
    provider: str
    model: str
    pass_name: str  # "pass1" | "pass2_accident" | ...
    article_id: str
    request_hash: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: int | None = None
    est_cost_usd: float | None = None
    response_id: str | None = None
    error: str | None = None
    response_content: str | None = None  # raw JSON content the LLM returned (cache source)
    extra: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def to_jsonl_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "pass": self.pass_name,
            "article_id": self.article_id,
            "request_hash": self.request_hash,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "est_cost_usd": self.est_cost_usd,
            "response_id": self.response_id,
            "error": self.error,
            "response_content": self.response_content,
            "extra": self.extra or None,
        }
