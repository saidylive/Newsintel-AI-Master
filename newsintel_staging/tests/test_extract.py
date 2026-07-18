"""Unit tests for newsintel_staging.extract — the distilled-model glue.

Covers the pure logic (normalisation, rules, NER assembly, the injected-model
EventExtractor). No torch/model needed: NER/RE are injected as plain callables.
"""
from __future__ import annotations

import pytest

from newsintel_staging.extract import (EventExtractor, apply_rules, assemble_entities,
                                       canon_entity, canon_location, canon_vehicle,
                                       is_fragment, is_timeofday, parse_pub_dt,
                                       resolve_date, split_sentences, strip_punct_span)


# --------------------------------------------------------------------------- #
# normalize — locations
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("surface,expected", [
    ("ঢাকা", "Dhaka"), ("ঢাকার", "Dhaka"), ("ঢাকায়", "Dhaka"),
    ("চট্টগ্রামের", "Chittagong"),
    ("সাভার", "Savar"),          # real -র place name must NOT be corrupted to সাভা
    ("Dhaka", "Dhaka"),           # already English
])
def test_canon_location(surface, expected):
    # only assert when the gazetteer is available; otherwise surfaces stay raw
    from newsintel_staging.extract.normalize import gazetteer_status
    if not gazetteer_status()["gazetteer"]:
        pytest.skip("gazetteer unavailable in this env")
    assert canon_location(surface) == expected


def test_canon_vehicle_collapses_case_forms():
    forms = ["ট্রেনের", "ট্রাক,", "ট্রাকের", "ট্রাকটি", "ট্রেনটির"]
    assert sorted({canon_vehicle(v) for v in forms}) == ["ট্রাক", "ট্রেন"]


def test_canon_vehicle_longest_prefix_not_greedy():
    # মাইক্রোবাস must not be clipped to বাস
    assert canon_vehicle("মাইক্রোবাসের") == "মাইক্রোবাস"


def test_canon_entity_strips_punct_for_other_types():
    assert canon_entity("রহিম,", "PERSON") == "রহিম"
    assert canon_entity("'Dhaka Police'", "ORG") == "Dhaka Police"


# --------------------------------------------------------------------------- #
# rules — death/injury counts on both sides of the verb
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("sentence,expected", [
    ("সাভারে সংঘর্ষে ৩ জন নিহত ও পাঁচ জন আহত হয়েছেন।", {"deaths": 3, "injuries": 5}),  # number-first
    ("গাজীপুরে ট্রাক, নিহত ২.", {"deaths": 2}),          # keyword-first (the bug that was fixed)
    ("মৃত্যু: ৩", {"deaths": 3}),
    ("নিহত ২, আহত ৫", {"deaths": 2, "injuries": 5}),     # tight: deaths=2, NOT 5
    ("12 killed and 30 injured in the crash", {"deaths": 12, "injuries": 30}),
])
def test_apply_rules(sentence, expected):
    assert apply_rules(sentence) == expected


# --------------------------------------------------------------------------- #
# dates
# --------------------------------------------------------------------------- #

def test_is_timeofday():
    assert is_timeofday("রাতে") and is_timeofday("দুপুরে")
    assert not is_timeofday("বুধবার") and not is_timeofday("গতকাল")


def test_resolve_relative_date():
    pub = parse_pub_dt("2024-07-10 06:00:00+00:00")   # a Wednesday
    assert pub is not None
    assert resolve_date("গতকাল", pub) == "2024-07-09"     # yesterday
    assert resolve_date("সোমবার", pub) == "2024-07-08"    # most recent Monday <= pub
    assert resolve_date("রাতে", pub) is None              # not a date


def test_parse_pub_dt_formats():
    assert parse_pub_dt("2024-07-02 06:04:05+00:00").year == 2024
    assert parse_pub_dt("2024-07-02").day == 2
    assert parse_pub_dt("") is None and parse_pub_dt(None) is None


# --------------------------------------------------------------------------- #
# NER assembly (fragments, punctuation)
# --------------------------------------------------------------------------- #

def test_is_fragment():
    assert is_fragment("ব", "LOCATION")          # 1-char debris
    assert not is_fragment("৫", "NUMBER")        # numbers exempt
    assert not is_fragment("Dhaka", "LOCATION")


def test_strip_punct_span():
    e = {"text": "floods.", "type": "DISASTER_TYPE", "start": 10, "end": 17, "score": 0.9}
    out = strip_punct_span(e)
    assert out["text"] == "floods" and out["end"] == out["start"] + 6


def test_assemble_entities_drops_debris_and_strips_punct():
    sent = "ঢাকায় বন্যা হয়েছে।"
    model_out = [
        {"word": "ঢাকা", "entity_group": "LOCATION", "start": 0, "end": 4, "score": 0.9},
        {"word": "ব", "entity_group": "LOCATION", "start": 6, "end": 7, "score": 0.4},  # debris
    ]
    ents = assemble_entities(sent, model_out)
    texts = [e["text"] for e in ents]
    assert "ঢাকা" in "".join(texts)
    assert "ব" not in [e["text"] for e in ents if e["type"] == "LOCATION" and len(e["text"]) == 1]


# --------------------------------------------------------------------------- #
# EventExtractor end-to-end with injected models
# --------------------------------------------------------------------------- #

def _fake_ner(sentence):
    """Tiny deterministic NER: tag known tokens. Returns assembled-entity shape."""
    out = []
    for surf, typ in [("সাভার", "LOCATION"), ("ট্রাক", "VEHICLE"), ("বাস", "VEHICLE")]:
        i = sentence.find(surf)
        if i >= 0:
            out.append({"text": surf, "type": typ, "start": i, "end": i + len(surf), "score": 0.9})
    return out


def test_extractor_end_to_end():
    ex = EventExtractor(ner_fn=_fake_ner, re_fn=None,
                        classifier_type={"a1": "accident"})
    ev = ex.extract("সাভারে বাস ও ট্রাকের সংঘর্ষে ৩ জন নিহত ও ৫ জন আহত।",
                    article_id="a1", published_at="2024-07-10")
    assert ev["event_type"] == "accident"
    assert ev["attributes"]["deaths"] == 3 and ev["attributes"]["injuries"] == 5
    assert 0.0 <= ev["confidence"] <= 1.0
    assert ev["article_id"] == "a1"
    # relations carry canonical tail + raw
    for r in ev["relations"]:
        assert "tail" in r and "tail_raw" in r


def test_extractor_empty_text_is_stable():
    ex = EventExtractor(ner_fn=_fake_ner)
    ev = ex.extract("", article_id="empty")
    assert ev["entities"] == [] and ev["attributes"] == {}
    assert ev["event_type"] == "unknown"


def test_split_sentences_bangla_danda():
    assert split_sentences("এক ঘটনা। দুই ঘটনা।") == ["এক ঘটনা।", "দুই ঘটনা।"]
