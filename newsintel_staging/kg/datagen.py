"""Teacher-LLM dataset generation: cached, validated, resumable calls.

Generalizes the KGExtractor pattern (ResponseCache + CostTracker +
corrective retry) so both the NER and RE dataset notebooks share one
code path. LLM usage here is DATASET GENERATION ONLY — production
inference is the fine-tuned XLM-R student.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from ..llm.base import LLMCall, LLMClientError, compute_request_hash
from ..llm.cost_tracker import CostTracker
from ..llm.response_cache import ResponseCache
from .ner_schema import (
    NERValidationError,
    SentenceEntities,
    build_ner_messages,
    parse_ner_response,
)
from .re_schema import (
    REValidationError,
    SentenceRelations,
    build_re_messages,
    parse_re_response,
)

logger = logging.getLogger(__name__)

_RETRY_NUDGE = (
    "\n\nYour previous answer was not valid JSON for the schema. "
    "Respond again with ONLY the JSON object."
)


@dataclass(slots=True)
class DatagenResult:
    """Uniform result row for both NER and RE labeling calls."""

    ref_id: str
    status: str  # "ok" | "invalid_json" | "error"
    payload: list[dict] = field(default_factory=list)  # entities OR relation rows
    warnings: list[str] = field(default_factory=list)
    cache_hit: bool = False
    latency_ms: int | None = None
    error: str | None = None


class TeacherAnnotator:
    """One provider-agnostic teacher for both annotation tasks.

    Parameters mirror :class:`~newsintel_staging.kg.extractor.KGExtractor`;
    the only difference is per-task ``(messages, schema, parser)`` wiring.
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

    # -- public task-specific entry points ------------------------------- #

    def annotate_ner(self, *, ref_id: str, sentence: str) -> DatagenResult:
        """Label one sentence with typed entities. Returns entity dicts."""
        messages = build_ner_messages(sentence)

        def parse(content: str) -> tuple[list[dict], list[str]]:
            entities, warnings = parse_ner_response(content, sentence)
            return [e.model_dump() for e in entities], warnings

        return self._run(
            ref_id=ref_id,
            messages=messages,
            schema=SentenceEntities.model_json_schema(),
            schema_name="sentence_entities",
            pass_name="kg_ner_datagen",
            parse=parse,
        )

    def annotate_relations(
        self, *, ref_id: str, sentence: str, entities: list[tuple[str, str]]
    ) -> DatagenResult:
        """Label relations among a sentence's entities. Returns triple dicts."""
        messages = build_re_messages(sentence, entities)

        def parse(content: str) -> tuple[list[dict], list[str]]:
            triples, warnings = parse_re_response(content, entities)
            return [t.model_dump() for t in triples], warnings

        return self._run(
            ref_id=ref_id,
            messages=messages,
            schema=SentenceRelations.model_json_schema(),
            schema_name="sentence_relations",
            pass_name="kg_re_datagen",
            parse=parse,
        )

    # -- shared machinery -------------------------------------------------- #

    def _run(
        self,
        *,
        ref_id: str,
        messages: list[dict],
        schema: dict,
        schema_name: str,
        pass_name: str,
        parse: Callable[[str], tuple[list[dict], list[str]]],
    ) -> DatagenResult:
        request_hash = compute_request_hash(self.client.model, messages)

        cached = self.cache.get(request_hash)
        if cached is not None:
            try:
                payload, warnings = parse(cached)
                return DatagenResult(
                    ref_id=ref_id, status="ok", payload=payload,
                    warnings=warnings, cache_hit=True,
                )
            except (NERValidationError, REValidationError):
                logger.debug("cached content invalid for %s — going live", ref_id)

        last_err: str | None = None
        live = list(messages)
        for _attempt in range(self.max_json_retries + 1):
            try:
                result = self.client.chat_json(
                    messages=live,
                    json_schema=schema,
                    schema_name=schema_name,
                    temperature=self.temperature,
                )
            except LLMClientError as exc:
                self._log(pass_name, ref_id, request_hash, error=str(exc))
                return DatagenResult(ref_id=ref_id, status="error", error=str(exc))

            try:
                payload, warnings = parse(result.content)
            except (NERValidationError, REValidationError) as exc:
                last_err = str(exc)
                live = list(messages)
                live.append({"role": "assistant", "content": result.content})
                live.append({"role": "user", "content": _RETRY_NUDGE})
                continue

            self._log(
                pass_name, ref_id, request_hash,
                chat_result=result, response_content=result.content,
            )
            self.cache.put(request_hash, result.content)
            return DatagenResult(
                ref_id=ref_id, status="ok", payload=payload,
                warnings=warnings, latency_ms=result.latency_ms,
            )

        self._log(pass_name, ref_id, request_hash, error=f"invalid_json: {last_err}")
        return DatagenResult(ref_id=ref_id, status="invalid_json", error=last_err)

    def _log(
        self,
        pass_name: str,
        ref_id: str,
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
                pass_name=pass_name,
                article_id=ref_id,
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
