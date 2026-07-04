"""Tests for the stage-14 KG extraction layer (schemas / prompts / extractor)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from newsintel_staging.kg.assemble import build_kg_input, sparse_member_ids
from newsintel_staging.kg.extractor import KGExtractor
from newsintel_staging.kg.prompts import build_messages, build_user_prompt
from newsintel_staging.kg.schemas import (
    KGValidationError,
    allowed_relations,
    parse_and_validate,
)
from newsintel_staging.llm.base import ChatResult, compute_request_hash
from newsintel_staging.llm.response_cache import ResponseCache


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

VALID_RESPONSE = json.dumps(
    {
        "entities": [
            {
                "mention": "Sheikh Rahim",
                "canonical": "Sheikh Rahim",
                "entity_type": "PERSON",
                "is_named": True,
                "role": "victim",
                "lang": "en",
            },
            {
                "mention": "RAB-7",
                "canonical": "RAB-7",
                "entity_type": "ORGANIZATION",
                "is_named": True,
                "role": "responder",
                "lang": "en",
            },
        ],
        "relations": [
            {
                "subject": "Sheikh Rahim",
                "relation": "victim_of",
                "object": "INCIDENT",
                "confidence": 0.95,
                "evidence": "Rahim was attacked",
            },
            {
                "subject": "INCIDENT",
                "relation": "investigated_by",
                "object": "RAB-7",
                "confidence": 0.9,
                "evidence": None,
            },
        ],
    }
)


class FakeClient:
    """Returns queued responses; records the messages it was called with."""

    provider_name = "fake"
    model = "fake-model"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat_json(self, *, messages, json_schema, schema_name, temperature=0.0):
        self.calls.append(messages)
        content = self.responses.pop(0)
        return ChatResult(
            content=content,
            response_id=None,
            model=self.model,
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=5,
            request_hash=compute_request_hash(self.model, messages),
            raw_response=None,
        )


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #


def test_valid_response_passes():
    extraction, warnings = parse_and_validate(VALID_RESPONSE, "crime")
    assert len(extraction.entities) == 2
    assert len(extraction.relations) == 2
    assert warnings == []


def test_markdown_fences_are_stripped():
    fenced = f"```json\n{VALID_RESPONSE}\n```"
    extraction, _ = parse_and_validate(fenced, "crime")
    assert len(extraction.entities) == 2


def test_hallucinated_relation_subject_is_dropped():
    data = json.loads(VALID_RESPONSE)
    data["relations"].append(
        {
            "subject": "Unknown Person",  # not in entities
            "relation": "victim_of",
            "object": "INCIDENT",
            "confidence": 0.8,
            "evidence": None,
        }
    )
    extraction, warnings = parse_and_validate(json.dumps(data), "crime")
    assert len(extraction.relations) == 2
    assert any("unknown subject" in w for w in warnings)


def test_relation_outside_event_type_vocab_is_dropped():
    data = json.loads(VALID_RESPONSE)
    data["relations"][0]["relation"] = "affects_crop"  # crop vocab, crime event
    extraction, warnings = parse_and_validate(json.dumps(data), "crime")
    assert len(extraction.relations) == 1
    assert any("not in crime vocab" in w for w in warnings)


def test_duplicate_entities_are_deduped():
    data = json.loads(VALID_RESPONSE)
    data["entities"].append(dict(data["entities"][0], mention="sheikh rahim"))
    extraction, _ = parse_and_validate(json.dumps(data), "crime")
    assert len(extraction.entities) == 2


def test_invalid_json_raises():
    with pytest.raises(KGValidationError):
        parse_and_validate("this is not json", "crime")


def test_allowed_relations_union():
    crime = allowed_relations("crime")
    assert "victim_of" in crime and "located_at" in crime
    assert "affects_crop" not in crime


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #


def test_user_prompt_embeds_vocab_and_bundle():
    prompt = build_user_prompt("crime", "EVENT (type=crime...)")
    assert "victim_of" in prompt
    assert "EVENT (type=crime...)" in prompt
    assert "INCIDENT" in prompt


def test_messages_shape():
    msgs = build_messages("accident", "bundle")
    assert [m["role"] for m in msgs] == ["system", "user"]


# --------------------------------------------------------------------------- #
# assemble
# --------------------------------------------------------------------------- #


def _payload_row(**over):
    row = {
        "incident_id": "inc-1",
        "event_type": "crime",
        "subtype": "robbery",
        "canonical_date": "2024-06-01",
        "district": "Dhaka",
        "location_text": None,
        "summary": "A robbery took place.",
        "members": [
            {"article_id": "a1", "summary": "Robbery in Dhaka.", "source": "x"}
        ],
        "evidence": [
            {
                "article_id": "a1",
                "field": "body",
                "text": "Robbers hit a bank. " * 8,  # >120 chars → no fallback needed
            }
        ],
    }
    row.update(over)
    return row


def test_build_kg_input_basic():
    df = pd.DataFrame([_payload_row()])
    out = build_kg_input(df)
    assert len(out) == 1
    r = out.iloc[0]
    assert r["incident_id"] == "inc-1"
    assert "Robbers hit a bank." in r["bundle_text"]
    assert not r["used_body_fallback"]


def test_body_fallback_only_for_sparse_events():
    sparse = _payload_row(incident_id="inc-2", evidence=[{"text": "short"}])
    df = pd.DataFrame([_payload_row(), sparse])
    ids = sparse_member_ids(df)
    assert ids == {"a1"}
    out = build_kg_input(df, body_lookup={"a1": "Full article body " * 20})
    by_id = out.set_index("incident_id")
    assert not by_id.loc["inc-1", "used_body_fallback"]
    assert by_id.loc["inc-2", "used_body_fallback"]
    assert "ARTICLE BODY EXCERPT" in by_id.loc["inc-2", "bundle_text"]


# --------------------------------------------------------------------------- #
# extractor
# --------------------------------------------------------------------------- #


def test_extractor_happy_path():
    client = FakeClient([VALID_RESPONSE])
    ex = KGExtractor(client)
    result = ex.extract(incident_id="inc-1", event_type="crime", bundle_text="text")
    assert result.status == "ok"
    assert result.entities[0]["canonical"] == "Sheikh Rahim"
    assert result.relations[0]["relation"] == "victim_of"
    assert not result.cache_hit


def test_extractor_retries_on_invalid_json_then_succeeds():
    client = FakeClient(["garbage not json", VALID_RESPONSE])
    ex = KGExtractor(client)
    result = ex.extract(incident_id="inc-1", event_type="crime", bundle_text="text")
    assert result.status == "ok"
    assert len(client.calls) == 2
    # corrective retry appends the bad answer + nudge
    assert client.calls[1][-1]["role"] == "user"
    assert "valid JSON" in client.calls[1][-1]["content"]


def test_extractor_gives_up_after_retries():
    client = FakeClient(["bad", "bad", "bad"])
    ex = KGExtractor(client, max_json_retries=2)
    result = ex.extract(incident_id="inc-1", event_type="crime", bundle_text="text")
    assert result.status == "invalid_json"


def test_extractor_cache_hit_skips_llm():
    client = FakeClient([])  # would raise if called
    messages = build_messages("crime", "text")
    h = compute_request_hash(client.model, messages)
    cache = ResponseCache({h: VALID_RESPONSE})
    ex = KGExtractor(client, cache=cache)
    result = ex.extract(incident_id="inc-1", event_type="crime", bundle_text="text")
    assert result.status == "ok"
    assert result.cache_hit
    assert client.calls == []
