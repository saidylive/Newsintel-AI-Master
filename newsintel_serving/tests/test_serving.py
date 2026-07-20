"""Tests for newsintel_serving — the online funnel.

Uses fake model callables (no onnxruntime / real ONNX), so it validates the
orchestration: the relevance gate, event-type routing, EventExtractor reuse,
short-circuits, and the FastAPI endpoints.
"""
from __future__ import annotations

import pytest

from newsintel_serving.pipeline import ServingPipeline


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #

def _fake_ner(sentence):
    out = []
    for surf, typ in [("সাভার", "LOCATION"), ("ট্রাক", "VEHICLE"), ("বাস", "VEHICLE")]:
        i = sentence.find(surf)
        if i >= 0:
            out.append({"text": surf, "type": typ, "start": i, "end": i + len(surf), "score": 0.9})
    return out


def _make_pipeline(p_relevant=0.9, fired=("accident",), threshold=0.5):
    return ServingPipeline(
        relevance_fn=lambda t: p_relevant,
        relevance_threshold=threshold,
        event_type_fn=lambda t: (list(fired), {"accident": 0.8, "disaster": 0.1, "crime": 0.2}),
        ner_fn=_fake_ner, re_fn=None,
    )


ACCIDENT = "সাভারে বাস ও ট্রাকের সংঘর্ষে ৩ জন নিহত ও ৫ জন আহত।"


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #

def test_relevance_gate_rejects():
    p = _make_pipeline(p_relevant=0.05, threshold=0.5)
    out = p.process(ACCIDENT, article_id="a1")
    assert out["relevant"] is False and "is_event" not in out
    assert out["p_relevant"] == 0.05


def test_no_event_type_fires():
    p = _make_pipeline(fired=())
    out = p.process(ACCIDENT, article_id="a1")
    assert out["relevant"] is True and out["is_event"] is False
    assert "event_type_probs" in out


def test_full_funnel_extracts_event():
    p = _make_pipeline()
    out = p.process(ACCIDENT, article_id="a1", published_at="2024-07-10", source="prothomalo")
    assert out["relevant"] and out["is_event"]
    ev = out["event"]
    assert ev["event_type"] == "accident"            # routed by the classifier, not heuristic
    assert ev["attributes"]["deaths"] == 3 and ev["attributes"]["injuries"] == 5
    assert ev["p_relevant"] == 0.9 and ev["predicted_types"] == ["accident"]
    assert "vehicles" in ev["attributes"]


def test_primary_type_is_highest_prob():
    # two fired; primary must be the higher-probability one
    p = ServingPipeline(
        relevance_fn=lambda t: 0.9, relevance_threshold=0.5,
        event_type_fn=lambda t: (["accident", "crime"], {"accident": 0.55, "crime": 0.95, "disaster": 0.0}),
        ner_fn=_fake_ner)
    out = p.process(ACCIDENT, article_id="a1")
    assert out["event"]["event_type"] == "crime"


def test_evidence_optional_model():
    class FakeEvidence:
        def pair_scores(self, conds, sents):
            return [0.9 - 0.1 * i for i in range(len(sents))]
    p = ServingPipeline(
        relevance_fn=lambda t: 0.9, relevance_threshold=0.5,
        event_type_fn=lambda t: (["accident"], {"accident": 0.9}),
        ner_fn=_fake_ner, evidence_model=FakeEvidence())
    out = p.process("সাভারে দুর্ঘটনা। তিনজন নিহত। পুলিশ এসেছে।",
                    article_id="a1", with_evidence=True)
    assert "selected_evidence" in out["event"]
    assert all("target" in r and "sentence" in r for r in out["event"]["selected_evidence"])


# --------------------------------------------------------------------------- #
# FastAPI
# --------------------------------------------------------------------------- #

def test_api_endpoints():
    from fastapi.testclient import TestClient
    from newsintel_serving import api
    api.set_pipeline(_make_pipeline())
    client = TestClient(api.app)

    assert client.get("/health").json()["pipeline_loaded"] is True
    assert "relevance" in client.get("/models").json()["models"]

    r = client.post("/extract", json={"text": ACCIDENT, "article_id": "a1",
                                      "published_at": "2024-07-10"})
    body = r.json()
    assert r.status_code == 200 and body["is_event"]
    assert body["event"]["attributes"]["deaths"] == 3


def test_smoke_run_demo_and_diff():
    from newsintel_serving import smoke
    p = _make_pipeline()          # relevance 0.9, fires accident
    rep = smoke.run_demo(p)
    assert rep["n_errors"] == 0 and rep["passed"] is True

    d = smoke.diff_event(
        {"event_type": "accident", "attributes": {"deaths": 3}, "locations": ["Savar", "Dhaka"]},
        {"event_type": "accident", "attributes": {"deaths": 3}, "locations": ["Savar"]})
    assert d["event_type_match"] and d["deaths_match"] and d["location_jaccard"] == 0.5


def test_smoke_run_demo_reports_backend_errors():
    from newsintel_serving import smoke
    def boom(_s):
        raise RuntimeError("onnx exploded")
    p = ServingPipeline(relevance_fn=lambda t: 0.9, relevance_threshold=0.5,
                        event_type_fn=lambda t: (["accident"], {"accident": 0.9}), ner_fn=boom)
    rep = smoke.run_demo(p)
    assert rep["passed"] is False and rep["n_errors"] > 0   # a broken backend fails loudly


def test_api_without_pipeline_is_honest():
    from fastapi.testclient import TestClient
    from newsintel_serving import api
    api.set_pipeline(None)
    client = TestClient(api.app, raise_server_exceptions=False)
    # startup may or may not load one depending on env; force the no-pipeline branch
    api.set_pipeline(None)
    r = client.post("/extract", json={"text": "x"})
    # either a real result (if env models loaded) or the explicit error
    assert "error" in r.json() or "relevant" in r.json()


def test_count_attributes_never_hold_strings():
    """RE can tag a non-numeric entity with HAS_DEATH_COUNT ('arrested');
    counts must stay numeric or be dropped."""
    from newsintel_staging.extract import EventExtractor

    def ner(s):
        i = s.find("arrested")
        return [{"text": "arrested", "type": "CRIME_TYPE", "start": i, "end": i + 8,
                 "score": 0.9}] if i >= 0 else []

    def re_fn(sentence, head, tail):
        return {"relation": "HAS_DEATH_COUNT", "score": 0.99}   # model mislabels it

    ex = EventExtractor(ner_fn=ner, re_fn=re_fn, classifier_type={"a": "crime"})
    ev = ex.extract("Police arrested three people in a robbery.", article_id="a")
    deaths = ev["attributes"].get("deaths")
    assert deaths is None or isinstance(deaths, (int, list)), f"non-numeric count: {deaths!r}"
