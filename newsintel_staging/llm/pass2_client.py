"""Pass-2 client — extract structured per-type events from one article.

One ``Pass2Client`` instance can extract any of the four target types; the
caller passes ``event_type`` per call. Internally dispatches to the right
prompt module + per-type Pydantic output model.

Provider-agnostic — accepts any object implementing
:class:`~newsintel_staging.llm.base.LLMChatClient`
(:class:`GroqClient`, :class:`OllamaClient`, or a fake for tests).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.events import PASS2_OUTPUT_MODELS

from .base import LLMCall, LLMChatClient, LLMClientError
from .cost_tracker import CostTracker
from .prompts import accident as accident_prompt
from .prompts import crime as crime_prompt
from .prompts import crop_report as crop_report_prompt
from .prompts import disaster as disaster_prompt

logger = logging.getLogger(__name__)


PASS_NAME_PREFIX: str = "pass2_"


# event_type → (prompt builder module, schema name string)
_PROMPT_DISPATCH: dict[str, tuple[Any, str]] = {
    "accident": (accident_prompt, "AccidentPass2Output"),
    "disaster": (disaster_prompt, "DisasterPass2Output"),
    "crop_report": (crop_report_prompt, "CropReportPass2Output"),
    "crime": (crime_prompt, "CrimePass2Output"),
}


class Pass2Client:
    """Per-type Pass-2 structured extractor.

    Parameters
    ----------
    llm_client:
        A configured chat client (``GroqClient`` or ``OllamaClient``).
    cost_tracker:
        Where to log each call. Pass ``None`` to disable logging.
    """

    def __init__(
        self,
        llm_client: LLMChatClient,
        cost_tracker: CostTracker | None,
    ) -> None:
        self.client = llm_client
        self.tracker = cost_tracker
        # Cache the JSON schema for every output model so we don't re-derive per call.
        self._schemas: dict[str, dict] = {
            t: model.model_json_schema() for t, model in PASS2_OUTPUT_MODELS.items()
        }

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def extract(
        self,
        article: CanonicalArticle,
        event_type: str,
    ) -> BaseModel:
        """Extract Pass-2 events of ``event_type`` from ``article``.

        Returns a validated ``*Pass2Output`` Pydantic model (specific type
        depends on ``event_type``).

        Raises
        ------
        LLMClientError
            On invalid event_type, network error, invalid JSON, or
            schema-validation failure. All paths log to the cost tracker.
        """
        if event_type not in _PROMPT_DISPATCH:
            raise LLMClientError(
                f"unknown event_type {event_type!r}; "
                f"expected one of {list(_PROMPT_DISPATCH)}"
            )
        prompt_mod, schema_name = _PROMPT_DISPATCH[event_type]
        output_model = PASS2_OUTPUT_MODELS[event_type]
        schema = self._schemas[event_type]

        messages = prompt_mod.build_messages(
            article_id=article.article_id,
            title=article.title,
            body=article.body,
            source=article.source,
            published_at=str(article.published_at) if article.published_at else None,
        )

        try:
            chat = self.client.chat_json(
                messages=messages,
                json_schema=schema,
                schema_name=schema_name,
            )
        except LLMClientError as exc:
            self._log_error(article.article_id, event_type, exc=exc)
            raise

        try:
            payload = json.loads(chat.content)
        except json.JSONDecodeError as exc:
            self._log_chat(article.article_id, event_type, chat, error=f"JSONDecodeError: {exc.msg}")
            raise LLMClientError(f"Pass-2 {event_type} returned invalid JSON: {exc.msg}") from exc

        # Repair article_id at the top level + within every nested event,
        # since LLMs occasionally substitute a placeholder.
        if payload.get("article_id") != article.article_id:
            logger.warning(
                "Pass-2 %s returned article_id=%r, expected %r — repairing.",
                event_type, payload.get("article_id"), article.article_id,
            )
            payload["article_id"] = article.article_id
        for ev in payload.get("events", []) or []:
            if isinstance(ev, dict):
                ev["article_id"] = article.article_id

        try:
            result = output_model.model_validate(payload)
        except ValidationError as exc:
            self._log_chat(
                article.article_id, event_type, chat,
                error=f"ValidationError: {exc.errors()[:1]}",
            )
            raise LLMClientError(
                f"Pass-2 {event_type} schema validation failed: {exc}"
            ) from exc

        self._log_chat(article.article_id, event_type, chat)
        return result

    # ------------------------------------------------------------------ #
    # Internal logging helpers
    # ------------------------------------------------------------------ #

    def _log_chat(self, article_id: str, event_type: str, chat, *, error: str | None = None) -> None:
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=f"{PASS_NAME_PREFIX}{event_type}",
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

    def _log_error(self, article_id: str, event_type: str, *, exc: BaseException) -> None:
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=f"{PASS_NAME_PREFIX}{event_type}",
                article_id=article_id,
                request_hash="",
                error=f"{type(exc).__name__}: {exc}",
            )
        )
