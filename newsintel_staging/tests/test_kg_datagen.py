"""Tests for the distillation-track modules: ner_schema / bio / re_schema / datagen."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from newsintel_staging.kg.assemble import explode_evidence_sentences
from newsintel_staging.kg.bio import (
    bengali_ratio,
    build_label_list,
    locate_entity_spans,
    spans_to_bio,
    tokenize_with_offsets,
)
from newsintel_staging.kg.datagen import TeacherAnnotator
from newsintel_staging.kg.ner_schema import (
    NER_ENTITY_TYPES,
    NERValidationError,
    parse_ner_response,
)
from newsintel_staging.kg.re_schema import (
    NO_RELATION,
    REValidationError,
    expand_to_pairs,
    parse_re_response,
)
from newsintel_staging.llm.base import ChatResult, compute_request_hash


SENT_EN = "A bus collided with a truck on the Dhaka-Aricha highway, killing 11 people."
SENT_BN = "গাইবান্ধায় ট্রাকের সঙ্গে মোটরসাইকেলের সংঘর্ষে দুইজন নিহত হয়েছেন।"


class FakeClient:
    provider_name = "fake"
    model = "fake-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(self, *, messages, json_schema, schema_name, temperature=0.0):
        self.calls.append(messages)
        return ChatResult(
            content=self.responses.pop(0), response_id=None, model=self.model,
            prompt_tokens=10, completion_tokens=10, total_tokens=20,
            latency_ms=1, request_hash=compute_request_hash(self.model, messages),
            raw_response=None,
        )


# --------------------------------------------------------------------------- #
# ner_schema
# --------------------------------------------------------------------------- #


def test_ner_grounding_drops_hallucinated_entities():
    raw = json.dumps({"entities": [
        {"text": "bus", "type": "VEHICLE"},
        {"text": "Chittagong", "type": "DISTRICT"},   # not in sentence
    ]})
    entities, warnings = parse_ner_response(raw, SENT_EN)
    assert [e.text for e in entities] == ["bus"]
    assert any("ungrounded" in w for w in warnings)


def test_ner_invalid_json_raises():
    with pytest.raises(NERValidationError):
        parse_ner_response("nope", SENT_EN)


def test_ner_rejects_unknown_type():
    raw = json.dumps({"entities": [{"text": "bus", "type": "ANIMAL"}]})
    with pytest.raises(NERValidationError):
        parse_ner_response(raw, SENT_EN)


# --------------------------------------------------------------------------- #
# bio
# --------------------------------------------------------------------------- #


def test_tokenize_handles_bengali():
    tokens = tokenize_with_offsets(SENT_BN)
    assert tokens[0][0] == "গাইবান্ধায়"
    assert tokens[-1][0] == "।"


def test_bengali_ratio():
    assert bengali_ratio(SENT_BN) > 0.9
    assert bengali_ratio(SENT_EN) == 0.0


def test_spans_and_bio_english():
    spans, warnings = locate_entity_spans(
        SENT_EN,
        [("bus", "VEHICLE"), ("truck", "VEHICLE"),
         ("Dhaka-Aricha highway", "ROAD"), ("11", "NUMBER")],
    )
    assert warnings == []
    words, tags = spans_to_bio(SENT_EN, spans)
    by_word = dict(zip(words, tags))
    assert by_word["bus"] == "B-VEHICLE"
    assert by_word["truck"] == "B-VEHICLE"
    assert by_word["11"] == "B-NUMBER"
    # multiword span: B- on first token, I- after (incl. the hyphen token)
    i = words.index("Dhaka")
    assert tags[i] == "B-ROAD"
    assert tags[i + 1] == "I-ROAD"  # '-'
    assert tags[i + 2] == "I-ROAD"  # 'Aricha'
    assert tags[i + 3] == "I-ROAD"  # 'highway'


def test_longer_span_wins_overlap():
    sent = "He died at Dhaka Medical College Hospital in Dhaka."
    spans, _ = locate_entity_spans(
        sent, [("Dhaka", "DISTRICT"), ("Dhaka Medical College Hospital", "HOSPITAL")]
    )
    # hospital claims its 'Dhaka'; the bare DISTRICT matches the later one
    assert [(s.entity_type, s.start) for s in spans] == [
        ("HOSPITAL", sent.find("Dhaka Medical")),
        ("DISTRICT", sent.rfind("Dhaka")),
    ]


def test_bio_bengali_roundtrip():
    spans, warnings = locate_entity_spans(
        SENT_BN, [("গাইবান্ধায়", "DISTRICT"), ("মোটরসাইকেলের", "VEHICLE"),
                  ("সংঘর্ষে", "EVENT"), ("দুইজন", "NUMBER")],
    )
    assert warnings == []
    words, tags = spans_to_bio(SENT_BN, spans)
    assert tags.count("O") == len(tags) - 4


def test_label_list_shape():
    labels = build_label_list(NER_ENTITY_TYPES)
    assert len(labels) == 1 + 2 * len(NER_ENTITY_TYPES)
    assert labels[0] == "O" and "B-PERSON" in labels and "I-CROP" in labels


# --------------------------------------------------------------------------- #
# re_schema
# --------------------------------------------------------------------------- #

ENTS = [("bus", "VEHICLE"), ("truck", "VEHICLE"), ("11", "NUMBER")]


def test_re_grounding_and_vocab():
    raw = json.dumps({"relations": [
        {"subject": "bus", "relation": "collided_with", "object": "truck"},
        {"subject": "bus", "relation": "flew_over", "object": "truck"},      # bad vocab
        {"subject": "car", "relation": "collided_with", "object": "truck"},  # ungrounded
    ]})
    triples, warnings = parse_re_response(raw, ENTS)
    assert len(triples) == 1
    assert len(warnings) == 2


def test_re_invalid_json_raises():
    with pytest.raises(REValidationError):
        parse_re_response("not json", ENTS)


def test_expand_to_pairs_adds_negatives():
    raw = json.dumps({"relations": [
        {"subject": "bus", "relation": "collided_with", "object": "truck"},
    ]})
    triples, _ = parse_re_response(raw, ENTS)
    rows = expand_to_pairs(ENTS, triples)
    assert len(rows) == 3  # C(3,2)
    labels = {(r["subject"], r["object"]): r["relation"] for r in rows}
    assert labels[("bus", "truck")] == "collided_with"
    assert labels[("bus", "11")] == NO_RELATION
    assert labels[("truck", "11")] == NO_RELATION


# --------------------------------------------------------------------------- #
# datagen (TeacherAnnotator)
# --------------------------------------------------------------------------- #


def test_annotate_ner_happy_path():
    client = FakeClient([json.dumps({"entities": [{"text": "bus", "type": "VEHICLE"}]})])
    r = TeacherAnnotator(client).annotate_ner(ref_id="s1", sentence=SENT_EN)
    assert r.status == "ok"
    assert r.payload == [{"text": "bus", "type": "VEHICLE"}]


def test_annotate_relations_retries_then_ok():
    good = json.dumps({"relations": [
        {"subject": "bus", "relation": "collided_with", "object": "truck"}
    ]})
    client = FakeClient(["garbage", good])
    r = TeacherAnnotator(client).annotate_relations(
        ref_id="s1", sentence=SENT_EN, entities=ENTS
    )
    assert r.status == "ok"
    assert len(client.calls) == 2
    assert r.payload[0]["relation"] == "collided_with"


# --------------------------------------------------------------------------- #
# assemble.explode_evidence_sentences
# --------------------------------------------------------------------------- #


def test_split_sentences_bengali_and_newlines():
    from newsintel_staging.kg.bio import split_sentences
    text = "ঢাকায় সংঘর্ষ হয়েছে। দুজন নিহত।\nPolice responded quickly. A case was filed!"
    out = split_sentences(text, min_chars=5)
    assert out == [
        "ঢাকায় সংঘর্ষ হয়েছে।",
        "দুজন নিহত।",
        "Police responded quickly.",
        "A case was filed!",
    ]


def test_explode_article_sentences_marks_evidence_and_maps_incident():
    from newsintel_staging.kg.assemble import explode_article_sentences

    payload = pd.DataFrame([{
        "incident_id": "inc-1",
        "event_type": "accident",
        "evidence": [{"article_id": "a1", "text": SENT_EN}],
        "members": [{"article_id": "a1", "summary": "s"}],
    }])
    articles = pd.DataFrame([{
        "article_id": "a1",
        "title": "Deadly highway crash",
        "body": f"{SENT_EN} Traffic resumed after two hours on the highway. tiny",
    }])
    out = explode_article_sentences(payload, articles)
    assert set(out["incident_id"]) == {"inc-1"}
    by_sent = out.set_index("sentence")["is_evidence"]
    assert by_sent[SENT_EN]                              # matched evidence
    assert not by_sent["Traffic resumed after two hours on the highway."]
    assert "tiny" not in by_sent.index                   # <20 chars filtered
    # title is included as a sentence unit
    assert "Deadly highway crash" in by_sent.index


def test_explode_evidence_sentences_dedupes_and_filters():
    df = pd.DataFrame([{
        "incident_id": "inc-1",
        "event_type": "accident",
        "evidence": [
            {"article_id": "a1", "text": SENT_EN},
            {"article_id": "a1", "text": SENT_EN},   # dup
            {"article_id": "a1", "text": "short"},    # <20 chars
        ],
    }])
    out = explode_evidence_sentences(df)
    assert len(out) == 1
    assert out.iloc[0]["sentence"] == SENT_EN
