"""Tests for ml.evaluation.e2e_v2 — ALL FIXTURES ARE SYNTHETIC (hand-written, not real data/results)."""
from __future__ import annotations

import json
import random
import runpy
from pathlib import Path

import pytest

from ml.evaluation import e2e_v2 as E

ORIG = Path(__file__).resolve().parents[1] / "ml" / "evaluation" / "evaluate_all.py"

# --- SYNTHETIC fixture: the extraction is actually correct, but written in Bengali script/digits ---------------
SILVER = [  # LLM-teacher style Pass-2 events (English values, ASCII digits)
    {"article_id": "a1", "event_index": 0, "event_type": "accident", "accident_subtype": "road", "death_count": 3,
     "injury_count": 5, "vehicles_involved": ["bus", "truck"], "location_text": "Savar, Dhaka",
     "event_date_text": "Monday", "summary": "bus truck collision", "evidence_spans": [{"text": "bus truck collision"}]},
    {"article_id": "a2", "event_index": 0, "event_type": "accident", "accident_subtype": "road", "death_count": 2,
     "location_text": "Dhaka", "summary": "x", "evidence_spans": [{"text": "road crash dhaka"}]},
    {"article_id": "a2", "event_index": 1, "event_type": "crime", "crime_subtype": "murder", "location_text": "Kushtia",
     "summary": "y", "evidence_spans": [{"text": "murder kushtia"}]},
]
PRED = [  # pipeline output in extraction_pipeline.extract_event format (Bengali surface forms)
    {"event_id": "e1", "article_id": "a1", "event_type": "accident", "locations": ["সাভারে", "ঢাকা"],
     "attributes": {"deaths": "৩", "injuries": "৫", "vehicles": ["বাস", "ট্রাক"]},
     "relations": [{"relation": "OCCURRED_IN", "tail": "সাভারে"}, {"relation": "HAS_DEATH_COUNT", "tail": "৩"},
                   {"relation": "INVOLVES_VEHICLE", "tail": "বাস"}, {"relation": "INVOLVES_VEHICLE", "tail": "ট্রাক"},
                   {"relation": "HAS_INJURY_COUNT", "tail": "৫"}], "evidence_sentences": ["bus truck collision"]},
    {"event_id": "e2", "article_id": "a2", "event_type": "accident", "locations": ["ঢাকা"],
     "attributes": {"deaths": "২"}, "relations": [{"relation": "OCCURRED_IN", "tail": "ঢাকা"},
                                                  {"relation": "HAS_DEATH_COUNT", "tail": "২"}],
     "evidence_sentences": ["road crash dhaka"]},
    {"event_id": "e3", "article_id": "a2", "event_type": "crime", "locations": ["কুষ্টিয়ায়"],
     "attributes": {"crime_type": "হত্যা"}, "relations": [{"relation": "HAS_CRIME_TYPE", "tail": "হত্যা"}, {"relation": "OCCURRED_IN", "tail": "কুষ্টিয়ায়"}],
     "evidence_sentences": ["murder kushtia"]},
]


def test_normalizers_synthetic():
    assert E.parse_number("৩") == 3 and E.parse_number("১,২০০") == 1200 and E.parse_number("তিন") == 3
    assert E.parse_number("five") == 5 and E.parse_number("২ লাখ") == 200000 and E.parse_number("5 lakh") == 500000
    assert E.parse_number("abc") is None and E.parse_number(True) is None
    assert E.parse_quantity("2 maund")[1] == "tonne" and E.parse_quantity("২০ টন") == (20.0, "tonne")
    assert E.norm_text("  ১২ \u200c Dhaka ") == "12 dhaka"
    assert E.canon_terms("crime_subtype", "হত্যা") == E.canon_terms("crime_subtype", "Murder")
    assert E.canon_terms("vehicles_involved", "ট্রাকের") == frozenset({"truck"})


def test_gazetteer_language_aware_synthetic():
    geo = E.get_geo()
    assert geo.available
    bn, en = E.resolve_cached("কুষ্টিয়ায়"), E.resolve_cached("Kushtia")
    assert E.geo_match(bn, en)
    assert E.geo_match(E.resolve_cached("সাভারে"), E.resolve_cached("Savar, Dhaka"))
    assert E.geo_match(E.resolve_cached("Barishal"), E.resolve_cached("Barisal"))   # skeleton path
    assert not E.geo_match(E.resolve_cached("Kushtia"), E.resolve_cached("Dhaka"))
    assert E.skeleton("Barishal") == E.skeleton("Barisal")


def test_legacy_scores_near_zero_while_v2_near_one():
    lg = E.legacy_scoring(PRED, SILVER)
    assert lg["field_exact_match"] == 0.0 and lg["entity_f1"]["locations_exact"] == 0.0
    assert lg["relation_f1"] == 0.0 and lg["entity_f1"]["locations_partial"] == 0.0
    assert lg["event_type_accuracy"] < 1.0          # a2 merged ref has a single majority type for two preds
    res = E.evaluate(PRED, SILVER, E.ScoreConfig(), n_boot=20)
    h = res["headline"]
    assert h["event_type_accuracy"] == 1.0 and h["field_exact_match"] == 1.0
    assert h["relation_f1"] == pytest.approx(1.0) and h["location_f1"] == pytest.approx(1.0)
    assert res["event_alignment"]["matched"] == 3 and res["event_alignment"]["unmatched_ref"] == 0
    # exact variant reported side by side and is stricter on locations ("সাভারে" vs "Savar, Dhaka")
    assert res["fields"]["exact"]["location"]["recall"] < res["fields"]["relaxed"]["location"]["recall"]
    assert res["fields"]["exact"]["micro_accuracy_on_refs"] == 1.0
    assert res["bootstrap_95ci"]["field_exact_match"]["lo"] <= 1.0


def test_event_level_alignment_beats_article_merge():
    """a2 has two silver events; merged ref scores both preds against one majority type."""
    merge = E.score_articles(PRED, SILVER, E.ScoreConfig(True, "merge", True))[0]
    event = E.score_articles(PRED, SILVER, E.ScoreConfig(True, "event", True))[0]
    am = E.summarize(E._sum(merge.values()))["headline"]["event_type_accuracy"]
    ae = E.summarize(E._sum(event.values()))["headline"]["event_type_accuracy"]
    assert am < ae == 1.0


def test_unmatched_events_become_fp_fn():
    preds = PRED[:2]                                   # drop the crime prediction → 1 FN event
    extra = PRED[0] | {"article_id": "a2", "event_id": "ex", "event_type": "disaster", "locations": ["চট্টগ্রাম"],
                       "attributes": {}, "relations": [], "evidence_sentences": ["zzz"]}
    res = E.evaluate(preds + [extra], SILVER, n_boot=0)
    al = res["event_alignment"]
    assert al["unmatched_ref"] >= 1 and al["unmatched_pred"] >= 1
    assert al["event_recall"] < 1.0 and al["event_precision"] < 1.0


def test_crop_report_reported_separately_and_counts_not_strings():
    silver = SILVER + [{"article_id": "a3", "event_type": "crop_report", "crop_name": "Aman paddy",
                        "yield_value": 20, "location_text": "Rajshahi", "summary": "s", "evidence_spans": [{"text": "aman rajshahi"}]}]
    pred = PRED + [{"event_id": "e4", "article_id": "a3", "event_type": "accident", "locations": ["রাজশাহী"],
                    "attributes": {"crop": "আমন", "production_amount": "২০ টন"}, "relations": [],
                    "evidence_sentences": ["aman rajshahi"]}]
    res = E.evaluate(pred, silver, n_boot=0)
    et = res["event_type"]
    assert et["accuracy_supported_classes"] == 1.0            # crop_report excluded from the 3-class score
    assert et["unsupported_types"]["crop_report"]["predicted_as"] == {"accident": 1}
    assert et["accuracy_all_aligned_incl_unsupported"] == pytest.approx(3 / 4)
    f = res["fields"]["relaxed"]["per_field"]
    assert f["crop_name"]["recall"] == 1.0 and f["yield_value"]["recall"] == 1.0   # "২০ টন" == 20 (unit stripped)
    assert "OCCURRED_ON" in res["relation_scope"]["excluded"]


def test_non_predictable_fields_flagged_not_scored():
    res = E.evaluate(PRED, SILVER, n_boot=0)
    assert "accident_subtype" in res["fields_not_scored"] and "victim_count" in res["fields_not_scored"]
    assert res["coverage"]["cov.accident_subtype"] == 2     # coverage still reported


def test_diagnostic_table_attributes_gain():
    df = E.diagnose(PRED, SILVER).set_index("config")
    assert df.iloc[0].field_exact_match == 0.0               # legacy
    assert df.loc["2_+normalization (digits/units/vocab/gazetteer)", "field_exact_match"] > 0.5   # <1: merged ref double-counted
    assert df.loc["3_+event_level_alignment", "event_type_accuracy"] == 1.0
    assert df.loc["loo_full_minus_normalization", "field_exact_match"] < 1.0
    assert df.loc["loo_full_minus_event_alignment", "event_type_accuracy"] < 1.0


def test_cli_writes_outputs(tmp_path):
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in PRED), encoding="utf-8")
    (tmp_path / "s.jsonl").write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in SILVER), encoding="utf-8")
    assert E.main(["--predictions", str(tmp_path / "p.jsonl"), "--silver", str(tmp_path / "s.jsonl"),
                   "--out", str(tmp_path / "o"), "--bootstrap", "10"]) == 0
    for f in ("e2e_v2_summary.json", "diagnostic_ablation.csv", "type_confusion.csv", "errors_fields_relations.csv",
              "per_field_relation_metrics.csv", "type_per_class.csv"):
        assert (tmp_path / "o" / f).exists()
    s = json.loads((tmp_path / "o" / "e2e_v2_summary.json").read_text())
    assert s["legacy"]["field_exact_match"] == 0.0 and s["v2"]["headline"]["field_exact_match"] == 1.0


def _random_fixture(seed: int = 7):
    """SYNTHETIC random mix of exact/partial/wrong values, to exercise every legacy code path."""
    rnd = random.Random(seed)
    locs, crimes = ["Dhaka", "Savar, Dhaka", "Kushtia", "Sylhet"], ["murder", "theft", "robbery"]
    silver, preds = [], []
    for i in range(40):
        aid = f"r{i}"
        for k in range(rnd.choice([1, 1, 2, 3])):
            t = rnd.choice(["accident", "disaster", "crime", "crop_report"])
            ev = {"article_id": aid, "event_index": k, "event_type": t, "location_text": rnd.choice(locs + [None]),
                  "summary": f"s{i}", "evidence_spans": []}
            if t == "accident":
                ev |= {"death_count": rnd.choice([None, 0, 1, 12]), "injury_count": rnd.choice([None, 3, 30]),
                       "vehicles_involved": rnd.sample(["bus", "truck", "car"], rnd.randint(0, 2))}
            if t == "crime":
                ev["crime_subtype"] = rnd.choice(crimes)
            if t == "crop_report":
                ev |= {"crop_name": "jute", "yield_value": rnd.choice([20.5, 20.0])}
            silver.append(ev)
        preds.append({"event_id": f"p{i}", "article_id": aid, "event_type": rnd.choice(["accident", "crime", "disaster", "unknown"]),
                      "locations": rnd.sample(["dhaka", "Savar", "kushtia", "Dhaka, Bangladesh", "ঢাকা"], rnd.randint(0, 3)),
                      "attributes": {"deaths": rnd.choice([0, 1, "12", 12]), "injuries": rnd.choice([3, 30]),
                                     "crime_type": rnd.choice(crimes + ["হত্যা"]), "crop": "jute", "vehicles": ["bus"]},
                      "relations": [{"relation": rnd.choice(["OCCURRED_IN", "HAS_DEATH_COUNT", "HAS_CRIME_TYPE"]),
                                     "tail": rnd.choice(["dhaka", "1", "12", "murder", "kush"])} for _ in range(rnd.randint(0, 3))]})
    return preds, silver


def test_legacy_scoring_reproduces_original_evaluator_arithmetic(tmp_path, monkeypatch, capsys):
    """Run the ORIGINAL notebook-08 source (unmodified) on synthetic data and compare its summary JSON."""
    preds, silver = _random_fixture()
    preds += PRED
    silver += SILVER
    root = tmp_path / "root"
    (root / "artifacts" / "generic").mkdir(parents=True)
    (root / "data" / "events").mkdir(parents=True)
    (root / "artifacts" / "generic" / "sample_extracted_events.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in preds), encoding="utf-8")
    (root / "data" / "events" / "silver.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in silver), encoding="utf-8")
    monkeypatch.setenv("NEWSINTEL_ROOT", str(root))
    runpy.run_path(str(ORIG), run_name="orig_eval")
    capsys.readouterr()
    orig = json.loads((root / "reports" / "generic" / "e2e_eval_summary.json").read_text())
    mine = E.legacy_scoring(preds, silver)
    assert mine["aligned_pairs"] == orig["aligned_pairs"] > 0
    assert mine["event_type_accuracy"] == orig["event_type_accuracy"]
    assert mine["entity_f1"] == orig["entity_f1"]
    assert mine["relation_f1"] == orig["relation_f1"]
    assert mine["field_exact_match"] == orig["field_exact_match"]
