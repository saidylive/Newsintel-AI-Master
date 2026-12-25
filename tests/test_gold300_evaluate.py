"""Gold-300 evaluation + adjudication (SYNTHETIC gold/predictions; no real labels)."""
from __future__ import annotations

import json

import pytest

from ml.evaluation.gold300 import adjudicate, evaluate
from ml.evaluation.gold300.__main__ import main
from ml.evaluation.gold300.common import write_json, write_jsonl
from tests.gold300_synth import gold_row

BODY = "Bus crash near Dhaka killed 3 people. Police arrested the driver. Farmers lost paddy."


def sp(text, t):
    s = BODY.index(text)
    return {"start": s, "end": s + len(text), "text": text, "event_type": t}


def _gold():
    return [
        gold_row("g1", ["accident"], BODY, [sp("Bus crash near Dhaka killed 3 people.", "accident")],
                 location="Dhaka", counts={"death_count": 3, "injury_count": None, "affected_count": None}),
        gold_row("g2", ["crime"], BODY, [sp("Police arrested the driver.", "crime")]),
        gold_row("g3", [], BODY),
        gold_row("g4", ["crop_report"], BODY, [sp("Farmers lost paddy.", "crop_report")]),
        gold_row("g5", ["accident", "crop_report"], BODY, [sp("Bus crash", "accident")]),
    ]


def _preds():
    return [
        {"article_id": "g1", "event_types": ["accident"], "location": "dhaka", "counts": {"death_count": 3},
         "evidence_spans": [{**sp("Bus crash near Dhaka killed 3 people.", "accident")}]},
        {"article_id": "g2", "event_types": ["accident"], "evidence_spans": []},  # wrong type
        {"article_id": "g3", "event_types": ["disaster"]},                         # false positive
        {"article_id": "g4", "event_types": []},                                   # crop-only: excluded from headline
        # g5 has no prediction -> counted missing
    ]


def test_refuses_non_gold():
    g = _gold()
    g[2]["label_provenance"] = "silver_llm"
    with pytest.raises(SystemExit, match="refusing"):
        evaluate.evaluate(g, _preds(), B=0)
    for bad in ({}, {"label_provenance": None}):
        row = _gold()
        row[0].pop("label_provenance")
        row[0].update(bad)
        with pytest.raises(SystemExit):
            evaluate.evaluate(row, _preds(), B=0)
    with pytest.raises(SystemExit):
        evaluate.evaluate([], _preds(), B=0)


def test_cli_refuses_non_gold(tmp_path):
    g = _gold()
    g[0]["label_provenance"] = "silver"
    write_jsonl(tmp_path / "g.jsonl", g)
    write_jsonl(tmp_path / "p.jsonl", _preds())
    with pytest.raises(SystemExit):
        main(["evaluate", "--gold", str(tmp_path / "g.jsonl"), "--predictions", str(tmp_path / "p.jsonl")])


def test_metrics_hand_computed_with_crop_separate():
    rep = evaluate.evaluate(_gold(), _preds(), B=0)
    o = rep["overall"]
    assert rep["n_missing_predictions"] == 1
    assert o["n_headline_articles"] == 4 and o["n_excluded_crop_report_only"] == 1  # g4 excluded
    h = o["headline_accident_disaster_crime"]
    # headline gold positives: g1,g2,g5 ; predicted positives: g1,g2,g3 -> tp=2 fp=1 fn=1
    d = h["event_detection"]
    assert (d["tp"], d["fp"], d["fn"]) == (2, 1, 1)
    per = h["event_type_per_label"]
    assert (per["accident"]["tp"], per["accident"]["fp"], per["accident"]["fn"]) == (1, 1, 1)  # g1 tp; g2 fp; g5 fn
    assert (per["crime"]["tp"], per["crime"]["fn"]) == (0, 1)
    assert (per["disaster"]["fp"]) == 1
    assert set(per) == {"accident", "disaster", "crime"}  # crop_report never in headline
    # evidence exact: gold spans (g1,g2,g5)=3, pred spans=1 (g1) -> tp=1 fp=0 fn=2
    e = h["evidence_exact"]
    assert (e["tp"], e["fp"], e["fn"]) == (1, 0, 2)
    assert h["location_accuracy"] == {"correct": 1, "denominator_gold_with_location": 1}
    assert h["count_exact_match"]["death_count"] == {"correct": 1, "denominator_gold_non_null": 1}
    c = o["extension_crop_report_SEPARATE"]["detection"]
    assert (c["tp"], c["fp"], c["fn"]) == (0, 0, 2)  # g4 + g5 gold crop, none predicted


def test_breakdowns_ci_and_denominators(tmp_path):
    key = {"g1": {"stratum": "accident", "pool": "rule_accepted"}, "g2": {"stratum": "crime", "pool": "rule_rejected"},
           "g3": {"stratum": "non_target", "pool": "rule_rejected"}, "g4": {"stratum": "crop_report", "pool": "rule_accepted"},
           "g5": {"stratum": "accident", "pool": "rule_accepted"}}
    rep = evaluate.evaluate(_gold(), _preds(), key, B=50, seed=2)
    assert set(rep["breakdowns"]["stratum"]) == {"accident", "crime", "non_target", "crop_report"}
    assert rep["breakdowns"]["pool"]["rule_rejected"]["n_articles"] == 2
    assert rep["breakdowns"]["language"]["en"]["n_articles"] == 5
    assert "bootstrap_ci95" in rep["overall"]
    assert rep == evaluate.evaluate(_gold(), _preds(), key, B=50, seed=2)  # seeded
    txt = evaluate.format_summary(rep)
    assert "tp=" in txt and "crop_report" in txt and "missing predictions, 1" in txt
    no_key = evaluate.evaluate(_gold(), _preds(), None, B=0)
    assert isinstance(no_key["breakdowns"]["stratum"], str)


def _ann(aid, who, **kw):
    r = gold_row(aid, ["accident"], BODY, [sp("Bus crash", "accident")])
    r.pop("label_provenance")
    r["annotator_id"] = who
    r.update(kw)
    return r


def test_adjudication_queue_and_merge(tmp_path):
    arts = {a: {"article_id": a, "title": "t", "body": BODY, "language": "en"} for a in ("g1", "g2", "g3")}
    A = [_ann("g1", "a01"), _ann("g2", "a01"), _ann("g3", "a01")]
    B = [_ann("g1", "a02"), _ann("g2", "a02", event_types=["accident", "crime"]), _ann("g3", "a02", location="Dhaka")]
    q = adjudicate.build_queue(A, B, arts)
    assert q["n_queued"] == 2 and q["n_agreed"] == 1
    assert {x["article_id"]: x["disagreement_fields"] for x in q["queue"]} == {
        "g2": ["event_types"], "g3": ["location"]}
    with pytest.raises(ValueError, match="pending"):
        adjudicate.merge_gold(A, B, [], arts)
    dec = [_ann("g2", "x", annotator_id=None, adjudicator_id="a03", event_types=["accident", "crime"],
                evidence_spans=[sp("Bus crash", "accident"), sp("Police arrested the driver.", "crime")]),
           _ann("g3", "x", annotator_id=None, adjudicator_id="a03", location="Dhaka")]
    m = adjudicate.merge_gold(A, B, dec, arts)
    gold = {g["article_id"]: g for g in m["gold"]}
    assert len(gold) == 3 and m["n_adjudicated"] == 2
    assert all(g["label_provenance"] == "human_gold" for g in gold.values())
    assert gold["g1"]["adjudicated"] is False and gold["g1"]["annotator_ids"] == ["a01", "a02"]
    assert gold["g2"]["adjudicator_id"] == "a03" and gold["g2"]["event_types"] == ["accident", "crime"]
    # same-annotator adjudication is rejected
    bad = [{**dec[0], "adjudicator_id": "a01"}, dec[1]]
    with pytest.raises(ValueError):
        adjudicate.merge_gold(A, B, bad, arts)
    # merged gold is directly scoreable
    rep = evaluate.evaluate(m["gold"], [], B=0)
    assert rep["n_gold"] == 3


def test_queue_requires_distinct_annotators():
    arts = {"g1": {"article_id": "g1", "title": "", "body": BODY, "language": "en"}}
    with pytest.raises(ValueError):
        adjudicate.build_queue([_ann("g1", "a01")], [_ann("g1", "a01")], arts)
