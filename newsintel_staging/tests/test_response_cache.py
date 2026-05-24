"""Tests for ``newsintel_staging.llm.response_cache`` + cache integration in clients."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from newsintel_staging.llm.base import LLMCall, compute_request_hash
from newsintel_staging.llm.cost_tracker import CostTracker
from newsintel_staging.llm.groq_client import GroqClient
from newsintel_staging.llm.pass1_client import Pass1Client
from newsintel_staging.llm.pass2_client import Pass2Client
from newsintel_staging.llm.response_cache import CacheStats, ResponseCache
from newsintel_staging.schemas.article import CanonicalArticle


# --------------------------------------------------------------------------- #
# Hash helper
# --------------------------------------------------------------------------- #


def test_compute_request_hash_is_stable() -> None:
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    h1 = compute_request_hash("m1", messages)
    h2 = compute_request_hash("m1", messages)
    assert h1 == h2
    assert len(h1) == 32  # MD5 hex


def test_compute_request_hash_differs_by_model() -> None:
    messages = [{"role": "user", "content": "x"}]
    assert compute_request_hash("m1", messages) != compute_request_hash("m2", messages)


def test_compute_request_hash_differs_by_message() -> None:
    assert (
        compute_request_hash("m", [{"role": "user", "content": "a"}])
        != compute_request_hash("m", [{"role": "user", "content": "b"}])
    )


# --------------------------------------------------------------------------- #
# ResponseCache standalone behavior
# --------------------------------------------------------------------------- #


def test_empty_cache_get_returns_none_and_tracks_miss() -> None:
    c = ResponseCache.disabled()
    assert c.get("any_hash") is None
    assert c.stats.lookups == 1
    assert c.stats.misses == 1
    assert c.stats.hits == 0
    assert c.stats.hit_rate == 0.0


def test_put_then_get_returns_content_and_tracks_hit() -> None:
    c = ResponseCache.disabled()
    c.put("h1", '{"foo": 1}')
    content = c.get("h1")
    assert content == '{"foo": 1}'
    assert c.stats.hits == 1
    assert c.stats.misses == 0


def test_hit_rate_with_mix() -> None:
    c = ResponseCache.disabled()
    c.put("h1", "v1")
    c.get("h1"); c.get("h1"); c.get("missing")
    assert c.stats.lookups == 3
    assert c.stats.hits == 2
    assert c.stats.hit_rate == 2 / 3


def test_put_skips_empty_keys_or_values() -> None:
    c = ResponseCache.disabled()
    c.put("", "v")        # empty key
    c.put("h", "")        # empty value
    assert len(c) == 0


def test_contains_and_len() -> None:
    c = ResponseCache.disabled()
    c.put("h", "v")
    assert "h" in c
    assert "missing" not in c
    assert len(c) == 1


# --------------------------------------------------------------------------- #
# ResponseCache.from_log
# --------------------------------------------------------------------------- #


def test_from_log_loads_rows_with_response_content(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    log.write_text(
        '{"request_hash": "h1", "response_content": "{\\"a\\": 1}", "pass": "pass1"}\n'
        '{"request_hash": "h2", "response_content": "{\\"b\\": 2}", "pass": "pass1"}\n'
    )
    cache = ResponseCache.from_log(log)
    assert len(cache) == 2
    assert cache.get("h1") == '{"a": 1}'
    assert cache.get("h2") == '{"b": 2}'


def test_from_log_skips_rows_without_required_fields(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    log.write_text(
        '{"request_hash": "h1", "response_content": "{\\"a\\": 1}"}\n'
        '{"request_hash": "h2"}\n'                          # no content
        '{"response_content": "no hash"}\n'                  # no hash
        '{"request_hash": "", "response_content": "x"}\n'   # empty hash
        '{"pass": "cache_hit", "extra": {"cache_hit": true}}\n'  # synthetic marker
    )
    cache = ResponseCache.from_log(log)
    assert len(cache) == 1
    assert cache.get("h1") is not None


def test_from_log_last_write_wins(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    log.write_text(
        '{"request_hash": "h", "response_content": "OLD"}\n'
        '{"request_hash": "h", "response_content": "NEW"}\n'
    )
    cache = ResponseCache.from_log(log)
    assert cache.get("h") == "NEW"


def test_from_log_missing_file_returns_empty(tmp_path: Path) -> None:
    cache = ResponseCache.from_log(tmp_path / "does_not_exist.jsonl")
    assert len(cache) == 0


def test_from_log_skips_malformed_lines(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    log.write_text(
        '{"request_hash": "h1", "response_content": "ok"}\n'
        "this is not json\n"
        "\n"
        '{"request_hash": "h2", "response_content": "also ok"}\n'
    )
    assert len(ResponseCache.from_log(log)) == 2


# --------------------------------------------------------------------------- #
# Pass1Client cache integration
# --------------------------------------------------------------------------- #


# Borrow the fake-Groq plumbing pattern.
class _FakeMessage:
    def __init__(self, content: str) -> None: self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None: self.message = _FakeMessage(content)


class _FakeUsage:
    def __init__(self, p: int = 100, c: int = 50) -> None:
        self.prompt_tokens, self.completion_tokens, self.total_tokens = p, c, p + c


class _FakeResponse:
    id = "groq-fake-1"

    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()

    def model_dump(self, mode: str = "json") -> dict:
        return {"id": self.id, "choices": [{"message": {"content": self.choices[0].message.content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}


class _FakeChatCompletions:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self.contents.pop(0))


class _FakeGroqSdk:
    def __init__(self, contents: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(contents))


def _article(aid: str = "kaggle__test") -> CanonicalArticle:
    return CanonicalArticle(
        article_id=aid, title="Bus crash kills 3",
        body="Three were killed in a bus crash on the Dhaka-Comilla highway.",
        url="https://x", source="thedailystar",
        body_hash="0" * 32, word_count=12,
    )


def _pass1_response() -> str:
    return json.dumps({
        "article_id": "kaggle__test",
        "no_event": False,
        "events": [{
            "event_type": "accident",
            "evidence_text": "Three were killed in a bus crash on the Dhaka-Comilla highway.",
            "evidence_field": "body",
            "confidence": 0.9,
        }],
    })


def test_pass1_cache_hit_skips_llm_call(tmp_path: Path) -> None:
    tracker = CostTracker(tmp_path / "llm_calls.jsonl")
    sdk = _FakeGroqSdk([_pass1_response()])  # first call hits LLM
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    cache = ResponseCache.disabled()
    client = Pass1Client(groq, tracker, response_cache=cache)

    # First call: cache miss → LLM is called → cache populated
    r1 = client.classify(_article())
    assert r1.events[0].event_type == "accident"
    assert len(sdk.chat.completions.calls) == 1, "first call should hit LLM"
    assert len(cache) == 1

    # Second call (identical article): cache hit → LLM NOT called again
    r2 = client.classify(_article())
    assert r2.events[0].event_type == "accident"
    assert len(sdk.chat.completions.calls) == 1, "second call should NOT hit LLM"
    assert cache.stats.hits == 1


def test_pass1_cache_hit_logs_marker_row(tmp_path: Path) -> None:
    tracker = CostTracker(tmp_path / "llm_calls.jsonl")
    sdk = _FakeGroqSdk([_pass1_response()])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    cache = ResponseCache.disabled()
    client = Pass1Client(groq, tracker, response_cache=cache)
    client.classify(_article())  # miss → fills cache
    client.classify(_article())  # hit → logs synthetic row

    rows = [json.loads(l) for l in tracker.log_path.read_text().splitlines() if l.strip()]
    hits = [r for r in rows if (r.get("extra") or {}).get("cache_hit") is True]
    assert len(hits) == 1
    hit = hits[0]
    assert hit["est_cost_usd"] == 0.0
    assert hit["latency_ms"] == 0
    assert hit["response_id"] == "cached"


def test_pass1_first_call_logs_response_content(tmp_path: Path) -> None:
    """The fresh call must record response_content so future runs can hit cache."""
    tracker = CostTracker(tmp_path / "llm_calls.jsonl")
    sdk = _FakeGroqSdk([_pass1_response()])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    cache = ResponseCache.disabled()
    client = Pass1Client(groq, tracker, response_cache=cache)
    client.classify(_article())

    rows = [json.loads(l) for l in tracker.log_path.read_text().splitlines() if l.strip()]
    non_cache = [r for r in rows if not (r.get("extra") or {}).get("cache_hit")]
    assert len(non_cache) == 1
    assert non_cache[0]["response_content"] is not None
    assert json.loads(non_cache[0]["response_content"])["no_event"] is False


def test_pass1_with_no_cache_works_unchanged(tmp_path: Path) -> None:
    """response_cache=None should be a no-op — same behavior as before caching."""
    tracker = CostTracker(tmp_path / "llm_calls.jsonl")
    sdk = _FakeGroqSdk([_pass1_response(), _pass1_response()])
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    client = Pass1Client(groq, tracker, response_cache=None)
    client.classify(_article())
    client.classify(_article())
    assert len(sdk.chat.completions.calls) == 2, "without cache, both calls hit LLM"


# --------------------------------------------------------------------------- #
# Pass2Client cache integration (smoke check — pattern is identical)
# --------------------------------------------------------------------------- #


def _pass2_response() -> str:
    return json.dumps({
        "article_id": "kaggle__test",
        "events": [{
            "article_id": "kaggle__test",
            "event_type": "accident",
            "accident_subtype": "road",
            "death_count": 3, "injury_count": None, "missing_count": None,
            "vehicles_involved": ["bus"],
            "location_text": "Dhaka-Comilla highway", "event_date_text": None,
            "summary": "Bus crash on highway.",
            "evidence_spans": [{"field": "body", "text": "Three were killed in a bus crash on the Dhaka-Comilla highway."}],
            "confidence": 0.9,
        }],
    })


def test_pass2_cache_hit_skips_llm_call(tmp_path: Path) -> None:
    tracker = CostTracker(tmp_path / "llm_calls.jsonl")
    sdk = _FakeGroqSdk([_pass2_response()])  # one canned response — second call must hit cache
    groq = GroqClient(model="llama-3.3-70b-versatile", sdk_client=sdk)
    cache = ResponseCache.disabled()
    client = Pass2Client(groq, tracker, response_cache=cache)

    client.extract(_article(), "accident")
    assert len(sdk.chat.completions.calls) == 1
    client.extract(_article(), "accident")
    assert len(sdk.chat.completions.calls) == 1, "second call should use cache"
