"""Tests for ``newsintel_staging.llm.cost_tracker``."""

from __future__ import annotations

import json
from pathlib import Path

from newsintel_staging.llm.base import LLMCall
from newsintel_staging.llm.cost_tracker import (
    DEFAULT_RATES,
    CostTracker,
    ModelRate,
    estimate_cost_usd,
)


def test_estimate_cost_known_model() -> None:
    # Groq llama-3.3-70b-versatile: $0.59 / 1M input, $0.79 / 1M output.
    cost = estimate_cost_usd(
        "groq", "llama-3.3-70b-versatile",
        prompt_tokens=1_000_000, completion_tokens=1_000_000,
    )
    assert cost == round(0.59 + 0.79, 6)


def test_estimate_cost_unknown_model_returns_none() -> None:
    assert estimate_cost_usd("anthropic", "unobtainable", 100, 50) is None


def test_estimate_cost_returns_none_when_both_token_counts_missing() -> None:
    assert estimate_cost_usd("groq", "llama-3.3-70b-versatile", None, None) is None


def test_estimate_cost_with_custom_rate_table() -> None:
    custom = (ModelRate("provider", "model", input_per_1m=1.0, output_per_1m=2.0),)
    assert estimate_cost_usd("provider", "model", 1_000_000, 500_000, rates=custom) == round(1.0 + 1.0, 6)


def test_tracker_appends_one_line_per_call(tmp_path: Path) -> None:
    log = tmp_path / "subdir" / "llm_calls.jsonl"  # exercises mkdir
    tracker = CostTracker(log)
    call = LLMCall(
        timestamp=LLMCall.now_iso(),
        provider="groq",
        model="llama-3.3-70b-versatile",
        pass_name="pass1",
        article_id="kaggle__abc",
        request_hash="hash",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        latency_ms=42,
    )
    tracker.log(call)
    tracker.log(call)

    assert log.exists()
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    row = json.loads(lines[0])
    assert row["provider"] == "groq"
    assert row["article_id"] == "kaggle__abc"
    assert row["est_cost_usd"] is not None
    assert row["est_cost_usd"] > 0
    # est_cost_usd was filled in by the tracker, not by the caller.
    assert call.est_cost_usd is not None


def test_tracker_preserves_caller_provided_cost(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    tracker = CostTracker(log)
    call = LLMCall(
        timestamp=LLMCall.now_iso(),
        provider="groq",
        model="llama-3.3-70b-versatile",
        pass_name="pass1",
        article_id="kaggle__x",
        request_hash="hash",
        prompt_tokens=100, completion_tokens=50,
        est_cost_usd=0.123,  # pre-set
    )
    tracker.log(call)
    row = json.loads(log.read_text().strip())
    assert row["est_cost_usd"] == 0.123


def test_tracker_total_cost_sums_across_lines(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    tracker = CostTracker(log)
    for tokens in (1000, 2000, 3000):
        tracker.log(
            LLMCall(
                timestamp=LLMCall.now_iso(),
                provider="groq",
                model="llama-3.3-70b-versatile",
                pass_name="pass1",
                article_id=f"id-{tokens}",
                request_hash="h",
                prompt_tokens=tokens,
                completion_tokens=tokens // 2,
            )
        )
    total = tracker.total_cost_usd()
    expected = sum(
        estimate_cost_usd("groq", "llama-3.3-70b-versatile", t, t // 2)
        for t in (1000, 2000, 3000)
    )
    assert abs(total - expected) < 1e-9


def test_tracker_total_cost_empty_file() -> None:
    tracker = CostTracker(Path("/tmp/non-existent-file-for-test.jsonl"))
    assert tracker.total_cost_usd() == 0.0


def test_default_rates_include_pass1_model() -> None:
    found = [r for r in DEFAULT_RATES if r.model == "llama-3.3-70b-versatile"]
    assert found, "Pass-1 default model missing from DEFAULT_RATES"


def test_ollama_provider_is_always_zero_cost() -> None:
    # Any tokens, any model, ollama provider → 0.0 (local inference).
    assert estimate_cost_usd("ollama", "qwen2.5:7b-instruct", 1_000_000, 1_000_000) == 0.0
    assert estimate_cost_usd("ollama", "llama3.2:3b", 100, 50) == 0.0
    assert estimate_cost_usd("ollama", "any-tag", 1, 1) == 0.0
    # But still ``None`` when no tokens were reported (nothing to estimate).
    assert estimate_cost_usd("ollama", "qwen2.5:7b-instruct", None, None) is None
