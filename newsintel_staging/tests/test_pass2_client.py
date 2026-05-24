"""Tests for ``newsintel_staging.llm.pass2_client``. All mocked — no LLM calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.llm.cost_tracker import CostTracker
from newsintel_staging.llm.groq_client import GroqClient
from newsintel_staging.llm.pass2_client import Pass2Client
from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.events import (
    AccidentEvent,
    AccidentPass2Output,
    CrimeEvent,
    CrimePass2Output,
    DisasterEvent,
)


# --------------------------------------------------------------------------- #
# Fake Groq SDK (same shape as in test_pass1_client.py)
# --------------------------------------------------------------------------- #


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeUsage:
    def __init__(self, p: int, c: int) -> None:
        self.prompt_tokens = p
        self.completion_tokens = c
        self.total_tokens = p + c


class _FakeResponse:
    id = "groq-fake-pass2"

    def __init__(self, content: str, p: int = 1200, c: int = 80) -> None:
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage(p, c)

    def model_dump(self, mode: str = "json") -> dict:
        return {
            "id": self.id,
            "choices": [{"message": {"content": self.choices[0].message.content}}],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            },
        }


class _FakeChatCompletions:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.contents:
            raise RuntimeError("test fake ran out of canned responses")
        return _FakeResponse(self.contents.pop(0))


class _FakeGroqSdk:
    def __init__(self, contents: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(contents))


def _article(aid: str = "kaggle__test1") -> CanonicalArticle:
    return CanonicalArticle(
        article_id=aid,
        title="Three killed in Dhaka highway bus crash",
        body="Three were killed and seven injured when a bus overturned on the Dhaka-Comilla highway yesterday.",
        url="https://x/1",
        source="thedailystar",
        body_hash="0" * 32,
        word_count=18,
    )


@pytest.fixture()
def tracker(tmp_path: Path) -> CostTracker:
    return CostTracker(tmp_path / "llm_calls.jsonl")


def _build_client(contents: list[str], tracker: CostTracker | None) -> Pass2Client:
    sdk = _FakeGroqSdk(contents)
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    return Pass2Client(groq, tracker)


# --------------------------------------------------------------------------- #
# Happy paths — one per type
# --------------------------------------------------------------------------- #


def test_extract_accident_happy_path(tracker: CostTracker) -> None:
    payload = {
        "article_id": "kaggle__test1",
        "events": [
            {
                "article_id": "kaggle__test1",
                "event_type": "accident",
                "accident_subtype": "road",
                "death_count": 3,
                "injury_count": 7,
                "missing_count": None,
                "vehicles_involved": ["bus"],
                "location_text": "Dhaka-Comilla highway",
                "event_date_text": "yesterday",
                "summary": "A bus overturned on the Dhaka-Comilla highway, killing 3 and injuring 7.",
                "evidence_spans": [
                    {
                        "field": "body",
                        "text": "Three were killed and seven injured when a bus overturned on the Dhaka-Comilla highway yesterday.",
                    }
                ],
                "confidence": 0.95,
            }
        ],
    }
    client = _build_client([json.dumps(payload)], tracker)
    result = client.extract(_article(), "accident")

    assert isinstance(result, AccidentPass2Output)
    assert len(result.events) == 1
    assert isinstance(result.events[0], AccidentEvent)
    assert result.events[0].death_count == 3
    assert result.events[0].accident_subtype == "road"
    assert result.events[0].vehicles_involved == ["bus"]
    # Cost log written with event-type-specific pass name.
    row = json.loads(tracker.log_path.read_text().strip())
    assert row["pass"] == "pass2_accident"
    assert row["error"] is None


def test_extract_disaster_with_zero_events_returns_empty_output(tracker: CostTracker) -> None:
    # The article was Pass-1-tagged as disaster, but Pass-2 decided no extractable incident.
    payload = {"article_id": "kaggle__test1", "events": []}
    client = _build_client([json.dumps(payload)], tracker)
    result = client.extract(_article(), "disaster")
    assert result.article_id == "kaggle__test1"
    assert result.events == []


def test_extract_crime_handles_multiple_events_per_article(tracker: CostTracker) -> None:
    payload = {
        "article_id": "kaggle__test1",
        "events": [
            {
                "article_id": "kaggle__test1",
                "event_type": "crime",
                "crime_subtype": "robbery",
                "victim_count": None,
                "suspect_count": None,
                "arrested_count": None,
                "weapons": [],
                "location_text": "Mirzapur in Tangail",
                "event_date_text": "February 17",
                "summary": "A gang assaulted bus passengers and fled with valuables.",
                "evidence_spans": [
                    {"field": "body", "text": "On February 17, a gang took charge of a Rajshahi-bound bus."}
                ],
                "confidence": 0.95,
            },
            {
                "article_id": "kaggle__test1",
                "event_type": "crime",
                "crime_subtype": "robbery",
                "victim_count": None,
                "suspect_count": None,
                "arrested_count": None,
                "weapons": [],
                "location_text": "Patnitala, Naogaon",
                "event_date_text": "February 23",
                "summary": "Robbers blocked a highway and attacked vehicles, stealing valuables.",
                "evidence_spans": [
                    {"field": "body", "text": "On February 23, robbers blocked a highway in Patnitala."}
                ],
                "confidence": 0.95,
            },
        ],
    }
    client = _build_client([json.dumps(payload)], tracker)
    result = client.extract(_article(), "crime")

    assert isinstance(result, CrimePass2Output)
    assert len(result.events) == 2
    assert all(isinstance(e, CrimeEvent) for e in result.events)
    assert result.events[0].crime_subtype == "robbery"


def test_extract_repairs_mismatched_article_id_at_outer_and_inner_levels(tracker: CostTracker) -> None:
    payload = {
        "article_id": "WRONG_OUTER",
        "events": [
            {
                "article_id": "WRONG_INNER",
                "event_type": "accident",
                "accident_subtype": "road",
                "death_count": None,
                "injury_count": None,
                "missing_count": None,
                "vehicles_involved": [],
                "location_text": None,
                "event_date_text": None,
                "summary": "Generic summary.",
                "evidence_spans": [{"field": "body", "text": "Some evidence."}],
                "confidence": 0.5,
            }
        ],
    }
    client = _build_client([json.dumps(payload)], tracker)
    result = client.extract(_article("kaggle__correct"), "accident")
    assert result.article_id == "kaggle__correct"
    assert result.events[0].article_id == "kaggle__correct"


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #


def test_extract_unknown_event_type_raises(tracker: CostTracker) -> None:
    client = _build_client([], tracker)
    with pytest.raises(LLMClientError, match="unknown event_type"):
        client.extract(_article(), "tornado-attack")


def test_extract_invalid_json_logs_and_raises(tracker: CostTracker) -> None:
    client = _build_client(["this is not json"], tracker)
    with pytest.raises(LLMClientError, match="invalid JSON"):
        client.extract(_article(), "accident")
    row = json.loads(tracker.log_path.read_text().strip())
    assert "JSONDecodeError" in row["error"]
    assert row["pass"] == "pass2_accident"


def test_extract_schema_violation_logs_and_raises(tracker: CostTracker) -> None:
    # Missing required fields (summary, evidence_spans, confidence).
    bad_payload = {
        "article_id": "kaggle__test1",
        "events": [
            {
                "article_id": "kaggle__test1",
                "event_type": "accident",
                "accident_subtype": "road",
            }
        ],
    }
    client = _build_client([json.dumps(bad_payload)], tracker)
    with pytest.raises(LLMClientError, match="schema validation"):
        client.extract(_article(), "accident")
    row = json.loads(tracker.log_path.read_text().strip())
    assert "ValidationError" in row["error"]


# --------------------------------------------------------------------------- #
# Dispatch: confirms each event_type sends the right schema_name
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Stage C-β regex hints integration
# --------------------------------------------------------------------------- #


def test_extract_passes_regex_hints_to_prompt(tracker: CostTracker) -> None:
    """When the article body has explicit counts, hints should appear in the user prompt."""
    # Article body has '3 were killed and 7 injured' — regex should find both.
    article = CanonicalArticle(
        article_id="kaggle__test1",
        title="Bus crash",
        body="3 were killed and 7 injured when a bus overturned on the highway.",
        url="https://x/1",
        source="thedailystar",
        body_hash="0" * 32,
        word_count=14,
    )
    # LLM returns null counts → merge should fill them in.
    payload = {
        "article_id": "kaggle__test1",
        "events": [{
            "article_id": "kaggle__test1",
            "event_type": "accident",
            "accident_subtype": "road",
            "death_count": None,      # LLM left this null
            "injury_count": None,     # LLM left this null
            "missing_count": None,
            "vehicles_involved": ["bus"],
            "location_text": None,
            "event_date_text": None,
            "summary": "Bus crash on highway.",
            "evidence_spans": [{"field": "body", "text": "a bus overturned on the highway."}],
            "confidence": 0.9,
        }],
    }
    sdk = _FakeGroqSdk([json.dumps(payload)])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    client = Pass2Client(groq, tracker)

    result = client.extract(article, "accident")

    # Hint block reached the user prompt.
    user_content = sdk.chat.completions.calls[0]["messages"][1]["content"]
    assert "Pre-extracted candidate counts" in user_content
    assert "death_count: 3" in user_content
    assert "injury_count: 7" in user_content

    # Merge filled the null fields from regex.
    assert result.events[0].death_count == 3
    assert result.events[0].injury_count == 7


def test_extract_does_not_overwrite_llm_values_with_regex(tracker: CostTracker) -> None:
    """When the LLM returns a non-null count, regex must NOT overwrite it."""
    article = CanonicalArticle(
        article_id="kaggle__test1",
        title="Bus crash",
        body="3 were killed in the crash.",
        url="https://x/1",
        source="thedailystar",
        body_hash="0" * 32,
        word_count=7,
    )
    # LLM says 5 (disagreeing with regex's 3); LLM should win.
    payload = {
        "article_id": "kaggle__test1",
        "events": [{
            "article_id": "kaggle__test1",
            "event_type": "accident",
            "accident_subtype": "road",
            "death_count": 5,
            "injury_count": None,
            "missing_count": None,
            "vehicles_involved": [],
            "location_text": None,
            "event_date_text": None,
            "summary": "Crash.",
            "evidence_spans": [{"field": "body", "text": "3 were killed in the crash."}],
            "confidence": 0.9,
        }],
    }
    sdk = _FakeGroqSdk([json.dumps(payload)])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    client = Pass2Client(groq, tracker)
    result = client.extract(article, "accident")
    assert result.events[0].death_count == 5  # LLM's value preserved, NOT regex's 3


def test_extract_omits_hint_block_when_no_regex_matches(tracker: CostTracker) -> None:
    """Article with no countable numbers → no hint block in prompt."""
    article = CanonicalArticle(
        article_id="kaggle__test1",
        title="Discussion of policy",
        body="A discussion of economic policy with no specific casualty numbers.",
        url="https://x/1",
        source="thedailystar",
        body_hash="0" * 32,
        word_count=12,
    )
    payload = {"article_id": "kaggle__test1", "events": []}
    sdk = _FakeGroqSdk([json.dumps(payload)])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    client = Pass2Client(groq, tracker)
    client.extract(article, "accident")
    user_content = sdk.chat.completions.calls[0]["messages"][1]["content"]
    assert "Pre-extracted candidate counts" not in user_content


@pytest.mark.parametrize(
    "event_type,expected_schema",
    [
        ("accident", "AccidentPass2Output"),
        ("disaster", "DisasterPass2Output"),
        ("crop_report", "CropReportPass2Output"),
        ("crime", "CrimePass2Output"),
    ],
)
def test_extract_dispatches_correct_schema_per_type(
    tracker: CostTracker, event_type: str, expected_schema: str
) -> None:
    payload = {"article_id": "kaggle__test1", "events": []}
    sdk = _FakeGroqSdk([json.dumps(payload)])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    client = Pass2Client(groq, tracker)
    client.extract(_article(), event_type)
    call = sdk.chat.completions.calls[0]
    assert call["response_format"]["json_schema"]["name"] == expected_schema
    # Pass-2 schemas are larger than Pass-1 — sanity check the schema is the right one.
    assert event_type in call["response_format"]["json_schema"]["schema"]["title"].lower() or \
        expected_schema in call["response_format"]["json_schema"]["schema"]["title"]
