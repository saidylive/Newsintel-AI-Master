"""Local Ollama chat-completions wrapper.

Mirror of :class:`~newsintel_staging.llm.groq_client.GroqClient` so
``Pass1Client`` / ``Pass2Client`` can swap providers without code changes.
Cost is always zero (local inference); :class:`CostTracker` short-circuits
for the ``"ollama"`` provider.

Key Ollama specifics
--------------------

- ``ollama.Client(host=...).chat(...)`` accepts a JSON schema dict as
  the ``format=`` argument. The server returns ``message.content`` as
  a JSON string that matches the schema (when the model cooperates).
- No ``response_id``. Token counts are exposed as ``prompt_eval_count``
  and ``eval_count`` on the response.
- Retries: same exponential backoff as Groq.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from .base import ChatResult, LLMClientError

logger = logging.getLogger(__name__)


DEFAULT_OLLAMA_HOST: str = "http://localhost:11434"


def _opt_int_env(name: str) -> int | None:
    """Return ``int(os.environ[name])`` or ``None`` if unset/blank/non-numeric."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring non-integer %s=%r", name, raw)
        return None


class OllamaClient:
    """Single-call wrapper around ``ollama.Client.chat``.

    Parameters
    ----------
    model:
        Ollama model tag (e.g. ``"qwen2.5:7b-instruct"``,
        ``"llama3.2:3b"``). Must already be pulled on the local server.
    host:
        Ollama server URL. Defaults to ``http://localhost:11434``.
    sdk_client:
        Optional pre-built ``ollama.Client`` instance — tests inject a fake.
    max_attempts:
        Retry count on transient failures (default 3).
    retry_base_seconds:
        Initial backoff in seconds; doubled per attempt (default 1.0).
    """

    provider_name: str = "ollama"

    def __init__(
        self,
        *,
        model: str,
        host: str = DEFAULT_OLLAMA_HOST,
        sdk_client: Any | None = None,
        max_attempts: int = 3,
        retry_base_seconds: float = 1.0,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.max_attempts = max_attempts
        self.retry_base_seconds = retry_base_seconds
        # num_ctx: context window. Ollama's default is 4096, which silently
        #   TRUNCATES long prompts. Bengali tokenizes to ~2-4x more tokens per
        #   char than English, so a ~5000-char Bengali body + system prompt +
        #   schema overflows 4096 and the model never sees the schema/
        #   instructions → invalid output + runaway generation (the real cause
        #   of the multi-minute hangs, NOT a slow model).
        # num_predict: hard cap on generated tokens. Stops runaway generation
        #   under grammar-constrained decoding before it fills the window.
        # Resolution order: explicit arg → OLLAMA_NUM_CTX / OLLAMA_NUM_PREDICT
        #   env var → None (leave Ollama's default). Env fallback lets a
        #   deployment fix Bengali truncation globally without touching every
        #   call site; absent env keeps the old behaviour (back-compat / tests).
        self.num_ctx = num_ctx if num_ctx is not None else _opt_int_env("OLLAMA_NUM_CTX")
        self.num_predict = (
            num_predict if num_predict is not None else _opt_int_env("OLLAMA_NUM_PREDICT")
        )

        if sdk_client is not None:
            self.sdk = sdk_client
            return

        try:
            import ollama
        except ImportError as exc:
            raise LLMClientError("'ollama' Python package is not installed") from exc

        self.sdk = ollama.Client(host=host)

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def chat_json(
        self,
        *,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        schema_name: str,  # accepted for protocol-compat; Ollama doesn't use it
        temperature: float = 0.0,
    ) -> ChatResult:
        """Run a chat completion with a JSON-schema ``format=`` argument."""
        # Local import to avoid a top-level dependency on groq_client.
        from .groq_client import _request_hash, _is_retryable, _response_to_dict

        request_hash = _request_hash(self.model, messages)

        options: dict[str, Any] = {"temperature": temperature}
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict

        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                response = self.sdk.chat(
                    model=self.model,
                    messages=messages,
                    format=json_schema,
                    options=options,
                )
            except Exception as exc:  # noqa: BLE001
                latency_ms = int((time.perf_counter() - t0) * 1000)
                last_exc = exc
                if attempt < self.max_attempts and _is_retryable(exc):
                    sleep_s = self.retry_base_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Ollama attempt %d/%d failed (%s); sleeping %.1fs",
                        attempt, self.max_attempts, type(exc).__name__, sleep_s,
                    )
                    time.sleep(sleep_s)
                    continue
                raise LLMClientError(
                    f"Ollama call failed after {attempt} attempt(s) "
                    f"(latency {latency_ms}ms): {exc}"
                ) from exc

            latency_ms = int((time.perf_counter() - t0) * 1000)
            raw_dict = _response_to_dict(response)
            content = _extract_content(response, raw_dict)
            usage = _extract_usage(raw_dict)
            return ChatResult(
                content=content,
                response_id=None,  # Ollama doesn't issue one
                model=self.model,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                latency_ms=latency_ms,
                request_hash=request_hash,
                raw_response=raw_dict,
            )

        raise LLMClientError(f"Ollama call failed: {last_exc}")


# --------------------------------------------------------------------------- #
# Helpers (module-level so tests can target them)
# --------------------------------------------------------------------------- #


def _extract_content(response: Any, raw_dict: dict) -> str:
    """Pull ``message.content`` off the SDK object or serialized dict."""
    # Object-style access (real ollama.ChatResponse).
    try:
        message = getattr(response, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if isinstance(content, str) and content:
                return content
    except (AttributeError, TypeError):
        pass

    # Dict-style fallback.
    if isinstance(raw_dict, dict):
        message = raw_dict.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]

    raise LLMClientError("Ollama response did not include message.content")


def _extract_usage(raw_dict: dict) -> dict[str, int | None]:
    """Map Ollama's ``prompt_eval_count`` / ``eval_count`` into token counts."""
    if not isinstance(raw_dict, dict):
        return {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
    prompt = raw_dict.get("prompt_eval_count")
    completion = raw_dict.get("eval_count")
    total: int | None
    if prompt is None and completion is None:
        total = None
    else:
        total = (prompt or 0) + (completion or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }
