"""Tests for ``newsintel_staging.llm.pass1_fallback_client``.

Uses stub Pass1Client instances — no real LLM, no encoder, no Ollama.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from newsintel_staging.llm.cost_tracker import CostTracker
from newsintel_staging.llm.pass1_fallback_client import (
    DEFAULT_FALLBACK_CONFIDENCE_THRESHOLD,
    Pass1FallbackClient,
)
from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.pass1 import Pass1Event, Pass1Output


# --------------------------------------------------------------------------- #
# Fakes — minimal Pass1Client-shaped stubs
# --------------------------------------------------------------------------- #


class _StubPass1Client:
    """Returns canned Pass1Output; records every call."""

    def __init__(self, *, model: str, response: Pass1Output) -> None:
        # Pass1FallbackClient pokes at `.client.model` for logging — mimic that.
        self.client = SimpleNamespace(model=model)
        self.response = response
        self.calls: list[str] = []

    def classify(self, article: CanonicalArticle) -> Pass1Output:
        self.calls.append(article.article_id)
        # Re-stamp article_id so the response matches the request.
        return Pass1Output(
            article_id=article.article_id,
            no_event=self.response.no_event,
            events=self.response.events,
        )


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _article(aid: str = "kaggle__test") -> CanonicalArticle:
    return CanonicalArticle(
        article_id=aid,
        title="Bus crash kills three",
        body="A bus overturned on the highway, killing three people.",
        url="https://x", source="thedailystar",
        body_hash="0" * 32, word_count=10,
    )


def _high_conf_event() -> Pass1Output:
    return Pass1Output(
        article_id="placeholder",
        no_event=False,
        events=[Pass1Event(
            event_type="accident",
            evidence_text="A bus overturned on the highway, killing three people.",
            evidence_field="body",
            confidence=0.95,
        )],
    )


def _low_conf_event() -> Pass1Output:
    return Pass1Output(
        article_id="placeholder",
        no_event=False,
        events=[Pass1Event(
            event_type="accident",
            evidence_text="A bus overturned on the highway, killing three people.",
            evidence_field="body",
            confidence=0.5,
        )],
    )


def _no_event() -> Pass1Output:
    return Pass1Output(article_id="placeholder", no_event=True, events=[])


@pytest.fixture()
def tracker(tmp_path: Path) -> CostTracker:
    return CostTracker(tmp_path / "llm_calls.jsonl")


# --------------------------------------------------------------------------- #
# Trust policy — when fallback fires and when it doesn't
# --------------------------------------------------------------------------- #


def test_high_confidence_no_fallback(tracker: CostTracker) -> None:
    primary = _StubPass1Client(model="m-primary", response=_high_conf_event())
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)

    result = fb.classify(_article())

    assert result.events[0].confidence == 0.95
    assert primary.calls == ["kaggle__test"]
    assert secondary.calls == [], "secondary should NOT have been called"


def test_low_confidence_triggers_fallback(tracker: CostTracker) -> None:
    primary = _StubPass1Client(model="m-primary", response=_low_conf_event())
    secondary = _StubPass1Client(
        model="m-secondary",
        response=Pass1Output(
            article_id="placeholder", no_event=False,
            events=[Pass1Event(
                event_type="accident",
                evidence_text="A bus overturned on the highway, killing three people.",
                evidence_field="body",
                confidence=0.92,  # secondary is more confident
            )],
        ),
    )
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)

    result = fb.classify(_article())

    # Result should be secondary's.
    assert result.events[0].confidence == 0.92
    assert primary.calls == ["kaggle__test"]
    assert secondary.calls == ["kaggle__test"], "secondary should have been called once"


def test_no_event_from_primary_is_trusted_no_fallback(tracker: CostTracker) -> None:
    primary = _StubPass1Client(model="m-primary", response=_no_event())
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)

    result = fb.classify(_article())

    assert result.no_event is True
    assert secondary.calls == [], "no_event should be trusted, secondary not called"


def test_threshold_boundary_exact_value_is_trusted(tracker: CostTracker) -> None:
    """confidence == threshold → no fallback (it's `< threshold`, not `<=`)."""
    primary = _StubPass1Client(
        model="m-primary",
        response=Pass1Output(
            article_id="placeholder", no_event=False,
            events=[Pass1Event(
                event_type="crime",
                evidence_text="A short evidence sentence about a crime.",
                evidence_field="body",
                confidence=0.7,
            )],
        ),
    )
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)

    result = fb.classify(_article())
    assert secondary.calls == []
    assert result.events[0].confidence == 0.7


def test_multi_event_uses_max_confidence(tracker: CostTracker) -> None:
    """Multiple events: trust if THE TOP one is high, even if lower ones are uncertain."""
    primary = _StubPass1Client(
        model="m-primary",
        response=Pass1Output(
            article_id="placeholder", no_event=False,
            events=[
                Pass1Event(event_type="accident", evidence_text="x", evidence_field="body", confidence=0.95),
                Pass1Event(event_type="crime",    evidence_text="y", evidence_field="body", confidence=0.4),  # low
            ],
        ),
    )
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)
    fb.classify(_article())
    assert secondary.calls == [], "top confidence is 0.95 — no fallback needed"


def test_multi_event_all_below_threshold_triggers_fallback(tracker: CostTracker) -> None:
    primary = _StubPass1Client(
        model="m-primary",
        response=Pass1Output(
            article_id="placeholder", no_event=False,
            events=[
                Pass1Event(event_type="accident", evidence_text="x", evidence_field="body", confidence=0.55),
                Pass1Event(event_type="crime",    evidence_text="y", evidence_field="body", confidence=0.6),
            ],
        ),
    )
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)
    fb.classify(_article())
    assert secondary.calls == ["kaggle__test"]


# --------------------------------------------------------------------------- #
# Logging — the synthetic pass1_fallback marker
# --------------------------------------------------------------------------- #


def test_fallback_logs_marker_row(tracker: CostTracker) -> None:
    primary = _StubPass1Client(model="m-primary", response=_low_conf_event())
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)
    fb.classify(_article())

    rows = [json.loads(l) for l in tracker.log_path.read_text().splitlines() if l.strip()]
    fallbacks = [r for r in rows if r.get("pass") == "pass1_fallback"]
    assert len(fallbacks) == 1
    f = fallbacks[0]
    assert f["article_id"] == "kaggle__test"
    assert f["provider"] == "staging"
    assert f["est_cost_usd"] == 0.0  # not a real LLM call
    assert f["extra"]["primary_model"] == "m-primary"
    assert f["extra"]["secondary_model"] == "m-secondary"
    assert f["extra"]["primary_top_confidence"] == 0.5
    assert f["extra"]["threshold"] == 0.7
    assert f["extra"]["primary_event_types"] == ["accident"]


def test_no_fallback_means_no_marker_row(tracker: CostTracker) -> None:
    primary = _StubPass1Client(model="m-primary", response=_high_conf_event())
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, tracker, confidence_threshold=0.7)
    fb.classify(_article())

    if not tracker.log_path.exists():
        return  # no rows at all — fine
    rows = [json.loads(l) for l in tracker.log_path.read_text().splitlines() if l.strip()]
    fallbacks = [r for r in rows if r.get("pass") == "pass1_fallback"]
    assert fallbacks == []


def test_fallback_with_no_tracker_does_not_crash() -> None:
    primary = _StubPass1Client(model="m-primary", response=_low_conf_event())
    secondary = _StubPass1Client(model="m-secondary", response=_high_conf_event())
    fb = Pass1FallbackClient(primary, secondary, cost_tracker=None, confidence_threshold=0.7)
    result = fb.classify(_article())
    # secondary's high_conf response is 0.95
    assert result.events[0].confidence == 0.95
    assert secondary.calls == ["kaggle__test"]


# --------------------------------------------------------------------------- #
# Init validation
# --------------------------------------------------------------------------- #


def test_threshold_must_be_in_unit_interval() -> None:
    primary = _StubPass1Client(model="m-primary", response=_no_event())
    secondary = _StubPass1Client(model="m-secondary", response=_no_event())
    with pytest.raises(ValueError, match="must be in"):
        Pass1FallbackClient(primary, secondary, confidence_threshold=1.5)
    with pytest.raises(ValueError, match="must be in"):
        Pass1FallbackClient(primary, secondary, confidence_threshold=-0.1)


def test_default_threshold_is_0_7() -> None:
    assert DEFAULT_FALLBACK_CONFIDENCE_THRESHOLD == 0.7
    primary = _StubPass1Client(model="m-primary", response=_no_event())
    secondary = _StubPass1Client(model="m-secondary", response=_no_event())
    fb = Pass1FallbackClient(primary, secondary)
    assert fb.confidence_threshold == 0.7
