"""Pass-1 client — classify one article into target event types.

Glues :class:`GroqClient` + :func:`build_pass1_messages` +
:class:`Pass1Output` together, and logs every call to a
:class:`CostTracker`.
"""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.pass1 import Pass1Output

from .base import LLMCall, LLMChatClient, LLMClientError, compute_request_hash
from .cost_tracker import CostTracker
from .prompts.pass1 import build_pass1_messages
from .response_cache import ResponseCache

logger = logging.getLogger(__name__)


PASS_NAME: str = "pass1"


class _CachedChat:
    """Drop-in stand-in for a ChatResult when serving from cache.

    Exposes the same attributes Pass1Client reads (`content`, `request_hash`,
    everything else is null/zero so logging shows the call as a cache hit).
    """

    __slots__ = ("content", "request_hash")

    def __init__(self, *, content: str, request_hash: str) -> None:
        self.content = content
        self.request_hash = request_hash

    @property
    def response_id(self) -> str:
        return "cached"

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0


class Pass1Client:
    """Pass-1 LLM classifier for one article at a time.

    Provider-agnostic: accepts any object satisfying the
    :class:`~newsintel_staging.llm.base.LLMChatClient` protocol
    (currently :class:`~newsintel_staging.llm.groq_client.GroqClient` or
    :class:`~newsintel_staging.llm.ollama_client.OllamaClient`).

    Parameters
    ----------
    llm_client:
        A configured chat client with ``provider_name``, ``model``, and a
        ``chat_json(messages, json_schema, schema_name) -> ChatResult`` method.
    cost_tracker:
        Where to log every call. Pass ``None`` to disable logging
        (useful for tests that don't care about the JSONL trail).
    """

    def __init__(
        self,
        llm_client: LLMChatClient,
        cost_tracker: CostTracker | None,
        *,
        response_cache: ResponseCache | None = None,
    ) -> None:
        self.client = llm_client
        self.tracker = cost_tracker
        self.cache = response_cache
        # Cache the schema dict so we don't regenerate it per call.
        self._schema = Pass1Output.model_json_schema()

    def classify(self, article: CanonicalArticle) -> Pass1Output:
        """Run Pass-1 on one article and return the validated Pass1Output.

        Cost-tracking semantics:
        - On success: one row logged with token counts + latency.
        - On failure (network, schema-validation, JSON parse): one row
          logged with ``error`` set. The exception is re-raised.
        """
        messages = build_pass1_messages(
            article_id=article.article_id,
            title=article.title,
            body=article.body,
            source=article.source,
        )

        # Cache check: identical (model, messages) → reuse prior response.
        request_hash = compute_request_hash(self.client.model, messages)
        cached_content = self.cache.get(request_hash) if self.cache is not None else None
        if cached_content is not None:
            chat = _CachedChat(content=cached_content, request_hash=request_hash)
            self._log_cache_hit(article.article_id, request_hash)
        else:
            try:
                chat = self.client.chat_json(
                    messages=messages,
                    json_schema=self._schema,
                    schema_name="Pass1Output",
                )
            except LLMClientError as exc:
                self._log_error(article.article_id, exc=exc)
                raise
            # Populate cache with the fresh response.
            if self.cache is not None:
                self.cache.put(request_hash, chat.content)

        # Parse + validate
        try:
            payload = json.loads(chat.content)
        except json.JSONDecodeError as exc:
            self._log_chat(article.article_id, chat, error=f"JSONDecodeError: {exc.msg}")
            raise LLMClientError(f"Pass-1 returned invalid JSON: {exc.msg}") from exc

        # The LLM sometimes ignores our article_id directive. Repair it so
        # downstream joins are reliable, but log a warning if it mismatched.
        if payload.get("article_id") != article.article_id:
            logger.warning(
                "Pass-1 returned article_id=%r, expected %r — repairing.",
                payload.get("article_id"),
                article.article_id,
            )
            payload["article_id"] = article.article_id

        try:
            result = Pass1Output.model_validate(payload)
        except ValidationError as exc:
            self._log_chat(article.article_id, chat, error=f"ValidationError: {exc.errors()[:1]}")
            raise LLMClientError(f"Pass-1 schema validation failed: {exc}") from exc

        self._log_chat(article.article_id, chat)
        return result

    # ------------------------------------------------------------------ #
    # Internal logging helpers
    # ------------------------------------------------------------------ #

    def _log_chat(self, article_id: str, chat, *, error: str | None = None) -> None:
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=PASS_NAME,
                article_id=article_id,
                request_hash=chat.request_hash,
                prompt_tokens=getattr(chat, "prompt_tokens", None),
                completion_tokens=getattr(chat, "completion_tokens", None),
                total_tokens=getattr(chat, "total_tokens", None),
                latency_ms=getattr(chat, "latency_ms", None),
                response_id=getattr(chat, "response_id", None),
                error=error,
                response_content=chat.content if error is None else None,
            )
        )

    def _log_cache_hit(self, article_id: str, request_hash: str) -> None:
        """Synthesize a near-empty row marking a cache hit (zero cost, zero latency)."""
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=PASS_NAME,
                article_id=article_id,
                request_hash=request_hash,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=0,
                est_cost_usd=0.0,
                response_id="cached",
                response_content=None,  # the original row already has the content
                extra={"cache_hit": True},
            )
        )

    def _log_error(self, article_id: str, *, exc: BaseException) -> None:
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=PASS_NAME,
                article_id=article_id,
                request_hash="",
                error=f"{type(exc).__name__}: {exc}",
            )
        )
