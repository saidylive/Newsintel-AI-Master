"""Minimal Groq chat-completions wrapper.

Direct ``groq.Groq`` usage with no backend imports (design Q12 = B).
Adds:

- JSON-schema response_format
- Simple exponential backoff on transient errors
- Latency timing
- Stable ``request_hash`` for the cost log

Pass-specific clients (``Pass1Client`` etc.) compose this; they don't
inherit from anything in ``backend/app/services/extraction/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from .base import ChatResult, LLMClientError

logger = logging.getLogger(__name__)

# Back-compat alias — older code (and one test) used the old name.
GroqChatResult = ChatResult


class GroqClient:
    """Single-call wrapper around ``groq.Groq().chat.completions.create``.

    Parameters
    ----------
    api_key:
        Groq API key. Use ``None`` to pull from ``GROQ_API_KEY`` env var.
    model:
        Model name (e.g. ``"llama-3.3-70b-versatile"``).
    sdk_client:
        Optional pre-built ``groq.Groq`` instance — tests inject a fake here.
    max_attempts:
        Number of attempts on transient failures (default 3).
    retry_base_seconds:
        Initial backoff in seconds; doubled per attempt (default 1.0).
    """

    provider_name: str = "groq"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str,
        sdk_client: Any | None = None,
        max_attempts: int = 3,
        retry_base_seconds: float = 1.0,
    ) -> None:
        self.model = model
        self.max_attempts = max_attempts
        self.retry_base_seconds = retry_base_seconds

        if sdk_client is not None:
            self.sdk = sdk_client
            return

        if not api_key:
            raise LLMClientError("GROQ_API_KEY is not configured")

        try:
            from groq import Groq
        except ImportError as exc:
            raise LLMClientError("'groq' Python package is not installed") from exc

        self.sdk = Groq(api_key=api_key)

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def chat_json(
        self,
        *,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        schema_name: str,
        temperature: float = 0.0,
    ) -> ChatResult:
        """Run a chat completion with a json_schema response_format.

        Returns the raw JSON content string + cost-tracking metadata.
        Callers are responsible for validating the JSON against their
        Pydantic schema.
        """
        request_hash = _request_hash(self.model, messages)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                response = self.sdk.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": False,
                            "schema": json_schema,
                        },
                    },
                    temperature=temperature,
                )
            except Exception as exc:  # noqa: BLE001 — provider errors are heterogeneous
                latency_ms = int((time.perf_counter() - t0) * 1000)
                last_exc = exc
                if attempt < self.max_attempts and _is_retryable(exc):
                    sleep_s = self.retry_base_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Groq attempt %d/%d failed (%s); sleeping %.1fs",
                        attempt, self.max_attempts, type(exc).__name__, sleep_s,
                    )
                    time.sleep(sleep_s)
                    continue
                raise LLMClientError(
                    f"Groq call failed after {attempt} attempt(s) "
                    f"(latency {latency_ms}ms): {exc}"
                ) from exc

            latency_ms = int((time.perf_counter() - t0) * 1000)
            raw_dict = _response_to_dict(response)
            content = _extract_content(response, raw_dict)
            usage = _extract_usage(response, raw_dict)
            return ChatResult(
                content=content,
                response_id=getattr(response, "id", None) or raw_dict.get("id"),
                model=self.model,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                latency_ms=latency_ms,
                request_hash=request_hash,
                raw_response=raw_dict,
            )

        # Unreachable — the loop either returns or raises — but keep mypy happy.
        raise LLMClientError(f"Groq call failed: {last_exc}")


# --------------------------------------------------------------------------- #
# Helpers (module-level so tests can target them)
# --------------------------------------------------------------------------- #


def _request_hash(model: str, messages: list[dict[str, Any]]) -> str:
    payload = json.dumps({"model": model, "messages": messages}, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _is_retryable(exc: Exception) -> bool:
    """Heuristic: retry on rate limits, connection errors, and 5xx-like names."""
    name = type(exc).__name__.lower()
    if any(token in name for token in ("ratelimit", "timeout", "connection", "apiconnection", "service")):
        return True
    msg = str(exc).lower()
    return any(t in msg for t in ("429", "503", "502", "504", "rate limit", "timeout"))


def _response_to_dict(response: Any) -> dict:
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    if isinstance(response, dict):
        return response
    return {"repr": repr(response)}


def _extract_content(response: Any, raw_dict: dict) -> str:
    # Object-style access (real Groq SDK).
    try:
        content = response.choices[0].message.content
        if isinstance(content, str) and content:
            return content
    except (AttributeError, IndexError, TypeError):
        pass
    # Dict-style fallback (defensive).
    choices = raw_dict.get("choices") if isinstance(raw_dict, dict) else None
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
    raise LLMClientError("Groq response did not include choices[0].message.content")


def _extract_usage(response: Any, raw_dict: dict) -> dict[str, int | None]:
    """Pull token counts off the SDK object or the serialized dict."""
    usage = getattr(response, "usage", None)
    if usage is not None:
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    u = raw_dict.get("usage") if isinstance(raw_dict, dict) else None
    if isinstance(u, dict):
        return {
            "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "total_tokens": u.get("total_tokens"),
        }
    return {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
