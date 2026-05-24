"""Second-opinion Pass-1 client.

Wraps a cheap primary :class:`Pass1Client` (e.g. Groq llama-3.1-8b-instant)
plus a more capable secondary client (e.g. Groq llama-3.3-70b-versatile).
The primary handles every article; the secondary only re-runs when the
primary's output is **uncertain** — defined as ``max(event.confidence) <
threshold`` for positive classifications.

Trust policy
------------

- ``no_event=True`` from the primary is trusted (no fallback).
- Positive classification with ``max(confidence) >= threshold`` is trusted.
- Positive classification with ``max(confidence) < threshold`` triggers a
  fallback call to the secondary; the secondary's result wins.

The fallback rate plus the two-call cost is logged so you can see what
the second-opinion pattern is costing vs saving.
"""

from __future__ import annotations

import logging

from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.pass1 import Pass1Output

from .base import LLMCall
from .cost_tracker import CostTracker
from .pass1_client import Pass1Client

logger = logging.getLogger(__name__)


DEFAULT_FALLBACK_CONFIDENCE_THRESHOLD: float = 0.7


class Pass1FallbackClient:
    """Primary → (low-confidence?) → secondary fallback.

    Parameters
    ----------
    primary:
        Cheap fast classifier (typically ``Pass1Client`` wrapping Groq 8b).
    secondary:
        More capable fallback (typically Groq 70b). Only invoked when the
        primary's top event confidence is below ``confidence_threshold``.
    cost_tracker:
        Optional ``CostTracker``. The underlying primary/secondary clients
        each log their own call. This wrapper additionally logs a tiny
        ``pass1_fallback`` synthetic event so analytics can compute the
        fallback rate.
    confidence_threshold:
        Below this, the primary's positive output is replaced by the
        secondary's. Default 0.7.
    """

    def __init__(
        self,
        primary: Pass1Client,
        secondary: Pass1Client,
        cost_tracker: CostTracker | None = None,
        *,
        confidence_threshold: float = DEFAULT_FALLBACK_CONFIDENCE_THRESHOLD,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0, 1]; got {confidence_threshold!r}"
            )
        self.primary = primary
        self.secondary = secondary
        self.tracker = cost_tracker
        self.confidence_threshold = confidence_threshold

    def classify(self, article: CanonicalArticle) -> Pass1Output:
        primary_result = self.primary.classify(article)
        if not self._needs_second_opinion(primary_result):
            return primary_result

        top_conf = max(e.confidence for e in primary_result.events)
        logger.info(
            "fallback triggered for %s: primary top_confidence=%.2f < %.2f",
            article.article_id, top_conf, self.confidence_threshold,
        )
        self._log_fallback_trigger(article.article_id, top_conf, primary_result)
        return self.secondary.classify(article)

    # ----------------------------------------------------------------- #
    # Internal
    # ----------------------------------------------------------------- #

    def _needs_second_opinion(self, result: Pass1Output) -> bool:
        """True when the primary's output is below the trust threshold.

        Conservative — only triggers on positive classifications with top
        confidence below threshold. ``no_event=True`` is always trusted
        (otherwise we double-charge for 80%+ of articles).
        """
        if result.no_event or not result.events:
            return False
        top_conf = max(e.confidence for e in result.events)
        return top_conf < self.confidence_threshold

    def _log_fallback_trigger(
        self,
        article_id: str,
        primary_top_confidence: float,
        primary_result: Pass1Output,
    ) -> None:
        """Synthesize a tiny log row marking that a fallback fired.

        Not an LLM call — just a marker for analytics. The actual cost
        from the secondary call gets logged by the secondary's own client.
        """
        if self.tracker is None:
            return
        self.tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider="staging",
                model="pass1_fallback_router",
                pass_name="pass1_fallback",
                article_id=article_id,
                request_hash="",  # not a real LLM call
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=0,
                est_cost_usd=0.0,
                extra={
                    "primary_top_confidence": primary_top_confidence,
                    "primary_model": self.primary.client.model,
                    "secondary_model": self.secondary.client.model,
                    "threshold": self.confidence_threshold,
                    "primary_event_types": sorted(
                        {str(e.event_type) for e in primary_result.events}
                    ),
                },
            )
        )
