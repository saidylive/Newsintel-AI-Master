"""Cost tracking for staging-pipeline LLM calls.

Every LLM call appends one JSON line to ``data/llm_calls/llm_calls.jsonl``.
This is the source of truth for the cost + quality dashboard (notebook 99).

Per-model rates are best-effort estimates as of 2025 (Groq published list
pricing). They are used only to compute ``est_cost_usd`` for the log; the
authoritative cost is whatever Groq actually bills.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from .base import LLMCall

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRate:
    """USD price per 1 million input / output tokens for one model."""

    provider: str
    model: str
    input_per_1m: float
    output_per_1m: float


# Best-effort published rates. Override via ``CostTracker(rates=...)`` to
# test different assumptions without editing this file.
#
# OpenRouter rates: https://openrouter.ai/models  (as of 2025-05)
# Models ending in ":free" have $0 cost on the free tier.
DEFAULT_RATES: tuple[ModelRate, ...] = (
    # Groq
    ModelRate("groq", "llama-3.3-70b-versatile",  input_per_1m=0.59, output_per_1m=0.79),
    ModelRate("groq", "llama-3.1-70b-versatile",  input_per_1m=0.59, output_per_1m=0.79),
    ModelRate("groq", "llama-3.1-8b-instant",     input_per_1m=0.05, output_per_1m=0.08),
    ModelRate("groq", "llama3-70b-8192",           input_per_1m=0.59, output_per_1m=0.79),
    # OpenAI
    ModelRate("openai", "gpt-4.1-mini",  input_per_1m=0.40,  output_per_1m=1.60),
    ModelRate("openai", "gpt-4.1",       input_per_1m=2.00,  output_per_1m=8.00),
    ModelRate("openai", "gpt-4o",        input_per_1m=2.50,  output_per_1m=10.00),
    ModelRate("openai", "gpt-4o-mini",   input_per_1m=0.15,  output_per_1m=0.60),
    # OpenRouter — free tier (rate-limited but $0)
    ModelRate("openrouter", "meta-llama/llama-3.3-70b-instruct:free", input_per_1m=0.0, output_per_1m=0.0),
    ModelRate("openrouter", "meta-llama/llama-3.1-8b-instruct:free",  input_per_1m=0.0, output_per_1m=0.0),
    ModelRate("openrouter", "google/gemini-flash-1.5-8b:free",        input_per_1m=0.0, output_per_1m=0.0),
    ModelRate("openrouter", "google/gemini-2.0-flash-exp:free",       input_per_1m=0.0, output_per_1m=0.0),
    ModelRate("openrouter", "microsoft/phi-3-mini-128k-instruct:free",input_per_1m=0.0, output_per_1m=0.0),
    # OpenRouter — paid models
    ModelRate("openrouter", "meta-llama/llama-3.3-70b-instruct",      input_per_1m=0.12, output_per_1m=0.30),
    ModelRate("openrouter", "meta-llama/llama-3.1-8b-instruct",       input_per_1m=0.04, output_per_1m=0.04),
    ModelRate("openrouter", "google/gemini-flash-1.5",                input_per_1m=0.075, output_per_1m=0.30),
    ModelRate("openrouter", "google/gemini-2.0-flash",                input_per_1m=0.10,  output_per_1m=0.40),
    ModelRate("openrouter", "anthropic/claude-3.5-haiku",             input_per_1m=0.80,  output_per_1m=4.00),
    ModelRate("openrouter", "anthropic/claude-3.5-sonnet",            input_per_1m=3.00,  output_per_1m=15.00),
    ModelRate("openrouter", "qwen/qwen-2.5-72b-instruct",             input_per_1m=0.13,  output_per_1m=0.40),
)


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    rates: tuple[ModelRate, ...] = DEFAULT_RATES,
) -> float | None:
    """Return the estimated USD cost for one call, or ``None`` if unknown.

    Local providers (Ollama) always return ``0.0`` regardless of model —
    inference happens on the user's machine.
    """
    if prompt_tokens is None and completion_tokens is None:
        return None
    if provider == "ollama":
        return 0.0
    # OpenRouter ":free" models also have $0 cost; fall through to rate lookup
    # which returns 0.0 for those entries.
    rate = next(
        (r for r in rates if r.provider == provider and r.model == model),
        None,
    )
    if rate is None:
        return None
    p = (prompt_tokens or 0) * rate.input_per_1m / 1_000_000
    c = (completion_tokens or 0) * rate.output_per_1m / 1_000_000
    return round(p + c, 6)


class CostTracker:
    """Append-only LLM call logger.

    Thread-safe (a single lock guards the append). Each call is one JSON
    line; the file is opened in append mode per write so a long-running
    notebook can be killed without losing earlier rows.
    """

    def __init__(
        self,
        log_path: Path,
        *,
        rates: tuple[ModelRate, ...] = DEFAULT_RATES,
    ) -> None:
        self.log_path = log_path
        self.rates = rates
        self._lock = threading.Lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, call: LLMCall) -> LLMCall:
        """Persist a call and return it (with ``est_cost_usd`` filled in)."""
        if call.est_cost_usd is None:
            call.est_cost_usd = estimate_cost_usd(
                call.provider,
                call.model,
                call.prompt_tokens,
                call.completion_tokens,
                self.rates,
            )
        line = json.dumps(call.to_jsonl_dict(), ensure_ascii=False)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        return call

    def total_cost_usd(self) -> float:
        """Sum est_cost_usd across the entire log (small enough to scan)."""
        if not self.log_path.exists():
            return 0.0
        total = 0.0
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed line in %s", self.log_path)
                    continue
                if row.get("est_cost_usd"):
                    total += float(row["est_cost_usd"])
        return round(total, 6)
