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

from newsintel_staging.pipeline.regex_extract import (
    extract_counts_for_type,
    merge_regex_hints_into_event,
)
from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.events import PASS2_OUTPUT_MODELS

from .base import LLMCall, LLMChatClient, LLMClientError, compute_request_hash
from .cost_tracker import CostTracker
from .pass1_client import _CachedChat  # same cached-chat stand-in
from .prompts import accident as accident_prompt
from .prompts import crime as crime_prompt
from .prompts import crop_report as crop_report_prompt
from .prompts import disaster as disaster_prompt
from .response_cache import ResponseCache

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
        *,
        response_cache: ResponseCache | None = None,
    ) -> None:
        self.client = llm_client
        self.tracker = cost_tracker
        self.cache = response_cache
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

        # Stage C-β: regex-extract count fields up-front. Pass as hints to the
        # LLM (it can override) and merge into the payload before validation
        # (catches counts the LLM left null).
        regex_hints = extract_counts_for_type(article.body, event_type)

        messages = prompt_mod.build_messages(
            article_id=article.article_id,
            title=article.title,
            body=article.body,
            source=article.source,
            published_at=str(article.published_at) if article.published_at else None,
            regex_hints=regex_hints,
        )

        # Cache check first — identical (model, messages) reuses prior response.
        request_hash = compute_request_hash(self.client.model, messages)
        cached_content = self.cache.get(request_hash) if self.cache is not None else None
        if cached_content is not None:
            chat = _CachedChat(content=cached_content, request_hash=request_hash)
            self._log_cache_hit(article.article_id, event_type, request_hash)
        else:
            try:
                chat = self.client.chat_json(
                    messages=messages,
                    json_schema=schema,
                    schema_name=schema_name,
                )
            except LLMClientError as exc:
                self._log_error(article.article_id, event_type, exc=exc)
                raise
            if self.cache is not None:
                self.cache.put(request_hash, chat.content)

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
        # Stage C-β: merge regex hints into each event's count fields where the
        # LLM left them null. Also repair article_id at the event level.
        for i, ev in enumerate(payload.get("events", []) or []):
            if not isinstance(ev, dict):
                continue
            ev["article_id"] = article.article_id
            if regex_hints:
                merged = merge_regex_hints_into_event(ev, regex_hints)
                ev.clear()
                ev.update(merged)
                payload["events"][i] = ev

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
                prompt_tokens=getattr(chat, "prompt_tokens", None),
                completion_tokens=getattr(chat, "completion_tokens", None),
                total_tokens=getattr(chat, "total_tokens", None),
                latency_ms=getattr(chat, "latency_ms", None),
                response_id=getattr(chat, "response_id", None),
                error=error,
                response_content=chat.content if error is None else None,
            )
        )

    def _log_cache_hit(self, article_id: str, event_type: str, request_hash: str) -> None:
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=f"{PASS_NAME_PREFIX}{event_type}",
                article_id=article_id,
                request_hash=request_hash,
                prompt_tokens=0, completion_tokens=0, total_tokens=0,
                latency_ms=0, est_cost_usd=0.0,
                response_id="cached",
                extra={"cache_hit": True},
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
