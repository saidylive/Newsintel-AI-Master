"""KGExtractor — one validated NER+RE call per incident.

Composes the provider-agnostic chat clients (Ollama / Groq / OpenRouter)
with the ResponseCache and CostTracker, exactly like Pass1Client/Pass2Client.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..llm.base import LLMCall, LLMClientError, compute_request_hash
from ..llm.cost_tracker import CostTracker
from ..llm.response_cache import ResponseCache
from .prompts import build_messages
from .schemas import EventKGExtraction, KGValidationError, parse_and_validate

logger = logging.getLogger(__name__)

PASS_NAME = "kg_ner_re"

_RETRY_SUFFIX = (
    "\n\nYour previous answer was not valid JSON for the schema. "
    "Respond again with ONLY a JSON object: "
    '{"entities": [...], "relations": [...]}.'
)


@dataclass(slots=True)
class KGExtractionResult:
    """Flat, parquet-friendly result for one incident."""

    incident_id: str
    event_type: str
    status: str  # "ok" | "invalid_json" | "error"
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int | None = None
    cache_hit: bool = False
    error: str | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "event_type": self.event_type,
            "status": self.status,
            "entities": self.entities,
            "relations": self.relations,
            "warnings": self.warnings,
            "n_entities": len(self.entities),
            "n_relations": len(self.relations),
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "cache_hit": self.cache_hit,
            "error": self.error,
        }


class KGExtractor:
    """Joint NER + relation extraction for one incident at a time.

    Parameters
    ----------
    client:
        Any ``LLMChatClient`` (OllamaClient / GroqClient / OpenRouterClient).
    cache:
        ResponseCache over ``llm_calls.jsonl`` — re-runs are free.
    tracker:
        CostTracker appending to the same log (which feeds the cache next run).
    max_json_retries:
        Extra attempts with a corrective message when the model returns
        JSON that fails :func:`parse_and_validate`.
    """

    def __init__(
        self,
        client: Any,
        *,
        cache: ResponseCache | None = None,
        tracker: CostTracker | None = None,
        max_json_retries: int = 2,
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.cache = cache or ResponseCache.disabled()
        self.tracker = tracker
        self.max_json_retries = max_json_retries
        self.temperature = temperature
        self._schema = EventKGExtraction.model_json_schema()

    # ------------------------------------------------------------------ #

    def extract(
        self, *, incident_id: str, event_type: str, bundle_text: str
    ) -> KGExtractionResult:
        messages = build_messages(event_type, bundle_text)
        request_hash = compute_request_hash(self.client.model, messages)

        # -- cache path ------------------------------------------------- #
        cached = self.cache.get(request_hash)
        if cached is not None:
            try:
                extraction, warnings = parse_and_validate(cached, event_type)
                return self._ok(
                    incident_id, event_type, extraction, warnings, cache_hit=True
                )
            except KGValidationError:
                logger.debug("cached content invalid for %s — going live", incident_id)

        # -- live path with corrective retries --------------------------- #
        last_err: str | None = None
        live_messages = list(messages)
        for attempt in range(1, self.max_json_retries + 2):
            try:
                result = self.client.chat_json(
                    messages=live_messages,
                    json_schema=self._schema,
                    schema_name="event_kg_extraction",
                    temperature=self.temperature,
                )
            except LLMClientError as exc:
                self._log(incident_id, request_hash, error=str(exc))
                return KGExtractionResult(
                    incident_id=incident_id,
                    event_type=event_type,
                    status="error",
                    provider=self.client.provider_name,
                    model=self.client.model,
                    error=str(exc),
                )

            try:
                extraction, warnings = parse_and_validate(result.content, event_type)
            except KGValidationError as exc:
                last_err = str(exc)
                logger.warning(
                    "%s attempt %d invalid (%s) — retrying", incident_id, attempt, exc
                )
                # Append the bad answer + corrective nudge, keep temperature 0
                live_messages = list(messages)
                live_messages.append({"role": "assistant", "content": result.content})
                live_messages.append({"role": "user", "content": _RETRY_SUFFIX})
                continue

            # success — log under the ORIGINAL request hash so the cache
            # serves the validated content on the next run
            self._log(
                incident_id,
                request_hash,
                chat_result=result,
                response_content=result.content,
            )
            self.cache.put(request_hash, result.content)
            return self._ok(
                incident_id,
                event_type,
                extraction,
                warnings,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                latency_ms=result.latency_ms,
            )

        self._log(incident_id, request_hash, error=f"invalid_json: {last_err}")
        return KGExtractionResult(
            incident_id=incident_id,
            event_type=event_type,
            status="invalid_json",
            provider=self.client.provider_name,
            model=self.client.model,
            error=last_err,
        )

    # ------------------------------------------------------------------ #

    def _ok(
        self,
        incident_id: str,
        event_type: str,
        extraction: EventKGExtraction,
        warnings: list[str],
        *,
        cache_hit: bool = False,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        latency_ms: int | None = None,
    ) -> KGExtractionResult:
        return KGExtractionResult(
            incident_id=incident_id,
            event_type=event_type,
            status="ok",
            entities=[e.model_dump() for e in extraction.entities],
            relations=[r.model_dump() for r in extraction.relations],
            warnings=warnings,
            provider=self.client.provider_name,
            model=self.client.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cache_hit=cache_hit,
        )

    def _log(
        self,
        incident_id: str,
        request_hash: str,
        *,
        chat_result: Any | None = None,
        response_content: str | None = None,
        error: str | None = None,
    ) -> None:
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider=self.client.provider_name,
                model=self.client.model,
                pass_name=PASS_NAME,
                article_id=incident_id,
                request_hash=request_hash,
                prompt_tokens=getattr(chat_result, "prompt_tokens", None),
                completion_tokens=getattr(chat_result, "completion_tokens", None),
                total_tokens=getattr(chat_result, "total_tokens", None),
                latency_ms=getattr(chat_result, "latency_ms", None),
                response_id=getattr(chat_result, "response_id", None),
                response_content=response_content,
                error=error,
            )
        )
