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

from .base import LLMCall, LLMChatClient, LLMClientError
from .cost_tracker import CostTracker
from .prompts.pass1 import build_pass1_messages

logger = logging.getLogger(__name__)


PASS_NAME: str = "pass1"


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
    ) -> None:
        self.client = llm_client
        self.tracker = cost_tracker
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

        try:
            chat = self.client.chat_json(
                messages=messages,
                json_schema=self._schema,
                schema_name="Pass1Output",
            )
        except LLMClientError as exc:
            self._log_error(article.article_id, exc=exc)
            raise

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
                prompt_tokens=chat.prompt_tokens,
                completion_tokens=chat.completion_tokens,
                total_tokens=chat.total_tokens,
                latency_ms=chat.latency_ms,
                response_id=chat.response_id,
                error=error,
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
