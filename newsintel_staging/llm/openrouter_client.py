"""OpenRouter chat-completions wrapper for the staging pipeline.

OpenRouter exposes an OpenAI-compatible API at https://openrouter.ai/api/v1.
We use the ``openai`` SDK with a custom ``base_url`` — no extra dependency.

Rate-limiting notes
-------------------
Free-tier models (`:free` suffix) are rate-limited to ~20 req/min.
The SDK's built-in retry sleeps for as long as the ``Retry-After`` header says,
which can be tens of seconds and blocks the notebook indefinitely.

This client **disables the SDK's own retry** (``max_retries=0``) and owns all
retry logic:
- Reads ``Retry-After`` from the raw HTTP response when present and waits
  exactly that long before the next attempt.
- Falls back to exponential back-off for other transient errors.
- Enforces a ``min_request_interval_s`` floor between all calls (default 3 s)
  to stay inside free-tier RPM limits without hitting 429s at all.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from .base import ChatResult, LLMClientError, compute_request_hash

logger = logging.getLogger(__name__)

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Providers that ADVERTISE structured-output support but implement the JSON-schema
# grammar incorrectly: on non-trivial prompts (notably Bengali) the model emits a
# valid prefix then runs away on stray newlines/repetition until it hits the token
# limit (finish_reason="length") → invalid JSON. Observed empirically on Pass-1.
# OpenRouter load-balances across providers per request, so without this the same
# model is reliable on one call and garbage on the next. Excluded by default.
_DEFAULT_BAD_PROVIDERS = ("AkashML", "Inceptron")


def _env_list(name: str) -> list[str] | None:
    """Parse a comma-separated env var into a list, or None if unset/blank."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return [p.strip() for p in raw.split(",") if p.strip()]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")

# `:free` models share a separate rate-limited pool (≈20 req/min) regardless
# of billing tier. Paid models (no `:free`) have much higher limits.
_FREE_MODEL_INTERVAL_S = 3.0   # ~20 req/min safe floor
_PAID_MODEL_INTERVAL_S = 0.0   # paid tier: no enforced interval by default

_SENTINEL = object()  # marks "not supplied" for min_request_interval_s


class OpenRouterClient:
    """Single-call wrapper around OpenRouter via the ``openai`` SDK.

    Parameters
    ----------
    api_key:
        OpenRouter API key. Falls back to ``OPENROUTER_API_KEY`` env var.
    model:
        Full model id, e.g. ``"meta-llama/llama-3.3-70b-instruct"`` (paid)
        or ``"meta-llama/llama-3.3-70b-instruct:free"`` (free tier).
        **Important:** models with a ``:free`` suffix always use OpenRouter's
        free-tier pool and are rate-limited (~20 req/min) even with a paid
        API key. Use the non-``:free`` name to route through your paid quota.
    site_url:
        ``HTTP-Referer`` header for OpenRouter analytics.
    site_name:
        ``X-Title`` header for OpenRouter analytics.
    sdk_client:
        Pre-built ``openai.OpenAI`` instance — inject a fake for tests.
    max_attempts:
        Total attempts including the first try (default 5).
    retry_base_seconds:
        Initial exponential back-off seconds when ``Retry-After`` is absent.
    min_request_interval_s:
        Minimum wall-clock seconds between consecutive calls. When not set,
        auto-detected from the model name: 3 s for ``:free`` models, 0 s for
        paid models. Override explicitly to tune for your plan's rate limit.
    request_timeout_s:
        Seconds to wait for a response before raising a timeout error and
        retrying. Default 120 s. Covers slow model generation (large prompts
        on under-provisioned nodes) and silent connection drops.
    """

    provider_name: str = "openrouter"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str,
        site_url: str = "",
        site_name: str = "NewsIntel",
        sdk_client: Any | None = None,
        max_attempts: int = 5,
        retry_base_seconds: float = 2.0,
        min_request_interval_s: float = _SENTINEL,  # type: ignore[assignment]
        request_timeout_s: float = 120.0,
        provider_order: list[str] | None = None,
        provider_ignore: list[str] | None = None,
        require_parameters: bool | None = None,
        strict_schema: bool | None = None,
    ) -> None:
        self.model = model
        self.max_attempts = max_attempts
        self.retry_base_seconds = retry_base_seconds
        self.request_timeout_s = request_timeout_s

        # ── Provider routing (the fix for per-request bad-provider routing) ──
        # OpenRouter serves a model from many providers of varying quality.
        # We bias routing toward providers that implement structured outputs
        # correctly and away from ones that produce runaway/invalid JSON.
        # All knobs are env-overridable so this needs no code change to tune:
        #   OPENROUTER_PROVIDER_ORDER  — comma list, preferred providers first
        #   OPENROUTER_PROVIDER_IGNORE — comma list, providers to exclude
        #   OPENROUTER_REQUIRE_PARAMETERS / OPENROUTER_STRICT_SCHEMA — bools
        self.provider_order = provider_order if provider_order is not None else _env_list("OPENROUTER_PROVIDER_ORDER")
        ignore = provider_ignore if provider_ignore is not None else _env_list("OPENROUTER_PROVIDER_IGNORE")
        self.provider_ignore = ignore if ignore is not None else list(_DEFAULT_BAD_PROVIDERS)
        self.require_parameters = (
            require_parameters if require_parameters is not None
            else _env_bool("OPENROUTER_REQUIRE_PARAMETERS", True)
        )
        self.strict_schema = (
            strict_schema if strict_schema is not None
            else _env_bool("OPENROUTER_STRICT_SCHEMA", True)
        )
        self._provider_prefs = self._build_provider_prefs()
        # Auto-detect interval based on whether this is a `:free` model.
        if min_request_interval_s is _SENTINEL:
            self.min_request_interval_s = (
                _FREE_MODEL_INTERVAL_S if model.endswith(":free") else _PAID_MODEL_INTERVAL_S
            )
        else:
            self.min_request_interval_s = min_request_interval_s
        is_free = model.endswith(":free")
        logger.info(
            "OpenRouterClient: model=%s  tier=%s  interval=%.1fs",
            model, "free" if is_free else "paid", self.min_request_interval_s,
        )
        if is_free:
            logger.warning(
                "Model '%s' uses OpenRouter's FREE pool — rate-limited (~20 req/min) "
                "even with a paid API key. Drop ':free' to use your paid quota.",
                model,
            )
        self._last_call_time: float = 0.0

        if sdk_client is not None:
            self.sdk = sdk_client
            return

        if not api_key:
            import os
            api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise LLMClientError("OPENROUTER_API_KEY is not configured")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMClientError("'openai' Python package is not installed") from exc

        # max_retries=0 — we own all retry/backoff logic.
        # timeout — prevents silent connection hangs from blocking indefinitely;
        #   connect=10s (TLS handshake), read=request_timeout_s (model generation).
        try:
            import httpx as _httpx
            _timeout = _httpx.Timeout(
                connect=10.0,
                read=request_timeout_s,
                write=30.0,
                pool=10.0,
            )
        except ImportError:
            _timeout = request_timeout_s  # fall back to simple scalar

        self.sdk = OpenAI(
            api_key=api_key,
            base_url=_OPENROUTER_BASE_URL,
            max_retries=0,
            timeout=_timeout,
            default_headers={
                "HTTP-Referer": site_url,
                "X-Title": site_name,
            },
        )

    # --------------------------------------------------------------------- #
    # Public API (satisfies LLMChatClient protocol)
    # --------------------------------------------------------------------- #

    def chat_json(
        self,
        *,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        schema_name: str,
        temperature: float = 0.0,
    ) -> ChatResult:
        """Run a chat completion with a json_schema response_format."""
        request_hash = compute_request_hash(self.model, messages)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            # Throttle: ensure min gap between calls.
            self._throttle()

            t0 = time.perf_counter()
            try:
                create_kwargs: dict[str, Any] = dict(
                    model=self.model,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": self.strict_schema,
                            "schema": json_schema,
                        },
                    },
                    temperature=temperature,
                )
                if self._provider_prefs:
                    create_kwargs["extra_body"] = {"provider": self._provider_prefs}
                response = self.sdk.chat.completions.create(**create_kwargs)

                # Detect runaway/truncated generation. Some providers mishandle
                # the schema grammar and emit a valid prefix then loop on
                # newlines/repetition until the token cap (finish_reason="length"),
                # yielding invalid JSON. Treat as retryable: a retry re-routes
                # (allow_fallbacks) to another provider and usually succeeds.
                finish = _finish_reason(response)
                if finish == "length":
                    last_exc = LLMClientError(
                        f"OpenRouter response truncated (finish_reason=length) — "
                        f"likely provider runaway on structured output"
                    )
                    if attempt < self.max_attempts:
                        sleep_s = self.retry_base_seconds * (2 ** (attempt - 1))
                        logger.warning(
                            "OpenRouter runaway (attempt %d/%d, provider=%s); re-routing in %.1fs",
                            attempt, self.max_attempts, _provider_of(response), sleep_s,
                        )
                        self._last_call_time = time.monotonic()
                        time.sleep(sleep_s)
                        continue
                    raise last_exc
            except Exception as exc:  # noqa: BLE001
                latency_ms = int((time.perf_counter() - t0) * 1000)
                self._last_call_time = time.monotonic()
                last_exc = exc

                if attempt >= self.max_attempts or not _is_retryable(exc):
                    raise LLMClientError(
                        f"OpenRouter call failed after {attempt} attempt(s) "
                        f"(latency {latency_ms}ms): {exc}"
                    ) from exc

                # 429 — respect Retry-After header if present, else exponential back-off.
                retry_after = _parse_retry_after(exc)
                if retry_after is not None:
                    sleep_s = retry_after
                    logger.warning(
                        "OpenRouter 429 (attempt %d/%d) — Retry-After=%ss; waiting.",
                        attempt, self.max_attempts, sleep_s,
                    )
                else:
                    sleep_s = self.retry_base_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "OpenRouter attempt %d/%d failed (%s); back-off %.1fs",
                        attempt, self.max_attempts, type(exc).__name__, sleep_s,
                    )
                time.sleep(sleep_s)
                continue

            self._last_call_time = time.monotonic()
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

        raise LLMClientError(f"OpenRouter call failed: {last_exc}")

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _throttle(self) -> None:
        """Sleep if less than ``min_request_interval_s`` has elapsed since last call."""
        if self.min_request_interval_s <= 0:
            return
        elapsed = time.monotonic() - self._last_call_time
        gap = self.min_request_interval_s - elapsed
        if gap > 0:
            logger.debug("OpenRouter throttle: sleeping %.2fs", gap)
            time.sleep(gap)

    def _build_provider_prefs(self) -> dict[str, Any]:
        """Assemble the OpenRouter ``provider`` routing object from settings.

        See https://openrouter.ai/docs/features/provider-routing.
        """
        prefs: dict[str, Any] = {}
        if self.provider_order:
            prefs["order"] = self.provider_order
            prefs["allow_fallbacks"] = True  # still fall back if all pinned ones are down
        if self.provider_ignore:
            prefs["ignore"] = self.provider_ignore
        if self.require_parameters:
            prefs["require_parameters"] = True
        if prefs:
            logger.info("OpenRouter provider routing: %s", prefs)
        return prefs


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _finish_reason(response: Any) -> str | None:
    """Extract ``choices[0].finish_reason`` from an SDK object or dict."""
    try:
        fr = response.choices[0].finish_reason
        if fr:
            return str(fr)
    except (AttributeError, IndexError, TypeError):
        pass
    if isinstance(response, dict):
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            return choices[0].get("finish_reason")
    return None


def _provider_of(response: Any) -> str | None:
    """Best-effort extraction of the OpenRouter ``provider`` name for logging."""
    prov = getattr(response, "provider", None)
    if prov:
        return str(prov)
    if isinstance(response, dict):
        return response.get("provider")
    return None


def _parse_retry_after(exc: Exception) -> float | None:
    """Extract Retry-After seconds from an httpx / openai 429 exception.

    Returns ``None`` if the header is absent or the exception is not a 429.
    """
    # openai raises APIStatusError which carries the raw httpx response.
    response = getattr(exc, "response", None)
    if response is None:
        return None
    try:
        status = int(getattr(response, "status_code", 0))
    except (TypeError, ValueError):
        return None
    if status != 429:
        return None
    headers = getattr(response, "headers", {}) or {}
    ra = headers.get("retry-after") or headers.get("Retry-After")
    if ra is None:
        return None
    try:
        return float(ra)
    except (TypeError, ValueError):
        return None


def _is_retryable(exc: Exception) -> bool:
    """True for transient errors (429, 5xx, connection, timeout)."""
    # Check for Retry-After header (definitive 429 indicator).
    if _parse_retry_after(exc) is not None:
        return True
    name = type(exc).__name__.lower()
    if any(t in name for t in ("ratelimit", "timeout", "connection", "apiconnection", "service")):
        return True
    # httpx timeout/connect errors bubble up through the openai SDK
    try:
        import httpx
        if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError)):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    return any(t in msg for t in ("429", "503", "502", "504", "rate limit", "timeout", "timed out"))


def _response_to_dict(response: Any) -> dict:
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    if isinstance(response, dict):
        return response
    return {"repr": repr(response)}


def _extract_content(response: Any, raw_dict: dict) -> str:
    try:
        content = response.choices[0].message.content
        if isinstance(content, str) and content:
            return content
    except (AttributeError, IndexError, TypeError):
        pass
    choices = raw_dict.get("choices") if isinstance(raw_dict, dict) else None
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
    raise LLMClientError("OpenRouter response did not include choices[0].message.content")


def _extract_usage(response: Any, raw_dict: dict) -> dict[str, int | None]:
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
