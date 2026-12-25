"""Tests for ml.evaluation.e2e_protocols -- ALL FIXTURES ARE SYNTHETIC (hand-written; not real data, not results)."""
from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pytest

from ml.evaluation import e2e_protocols as P
from ml.evaluation import e2e_v2 as V2
from tests.test_e2e_v2 import PRED, SILVER


def m(field, pred, ref, cfg):
    """match_units on single values -> list of (pi, ri, rule)."""
    out, _, _ = P.match_units(field, P.make_units(field, [pred], cfg), P.make_units(field, [ref], cfg), cfg)
    return out


def ok(field, pred, ref, cfg):
    return bool(m(field, pred, ref, cfg))


def ev(aid, etype, idx=0, fields=None, rels=None, text="", extra=None):
    return P.Ev(aid, etype, idx, fields or {}, rels or [], text, extra or {}, None)


def score(ps, rs, cfg):
    return P.score_article(ps, rs, cfg, None, "a")


# ------------------------------------------------------------------ event alignment -------------------------------------
def test_event_alignment_one_to_one_unmatched_pred_fp_and_ref_fn():
    rs = [ev("a", "accident", 0, {"death_count": [3]}, text="bus crash"), ev("a", "crime", 1, {"crime_subtype": ["murder"]}, text="murder case")]
    ps = [ev("a", "accident", 0, {"death_count": [3]}, text="bus crash"), ev("a", "disaster", 0, {"disaster_subtype": ["flood"]}, text="flood")]
    pairs, up, ur = P.align(ps, rs, P.P2)
    assert len(pairs) == 2 and not up and not ur                       # Hungarian: min(n_p, n_r) pairs
    c = score(ps[:1], rs, P.P2)
    assert c["ev.matched"] == 1 and c["ev.unmatched_ref"] == 1 and c["ev.ref"] == 2 and c["ev.pred"] == 1
    assert c["f.crime_subtype.ref"] == 1 and c["f.crime_subtype.tp"] == 0   # FN of the unreachable event stays in the denominator
    c = score(ps, rs[:1], P.P2)
    assert c["ev.unmatched_pred"] == 1                                 # extra prediction is a false-positive event


def test_blind_alignment_does_not_use_scored_values_but_v2_similarity_does():
    rs = [ev("a", "accident", 0, {"location": ["Dhaka"]}, text="alpha beta"), ev("a", "accident", 1, {"location": ["Sylhet"]}, text="gamma delta")]
    p = ev("a", "accident", 0, {"location": ["Sylhet"]}, text="alpha beta")
    j_blind = P.align([p], rs, P.P2)[0][0][1]
    assert j_blind == 0                                                # picks by text/lead, ignoring the (agreeing) location
    # swapping the scored location does not change the blind choice
    p2 = ev("a", "accident", 0, {"location": ["Dhaka"]}, text="alpha beta")
    assert P.align([p2], rs, P.P2)[0][0][1] == 0


def test_article_level_p1_merges_references_legacy_style():
    rs = [ev("a", "accident", 0, {"death_count": [3]}), ev("a", "accident", 1, {"death_count": [5]})]
    p = ev("a", "accident", 0, {"death_count": [5]})
    c1, c2 = score([p], rs, P.P1), score([p], rs, P.P2)
    assert c1["f.death_count.ref"] == 2 and c1["f.death_count.tp"] == 1    # any-event credit
    assert c1["ev.ref"] == 1 and c2["ev.ref"] == 2


# ------------------------------------------------------------------ relaxed matching defects -------------------------------
def test_small_integer_tolerance_defect_9_vs_10_and_0_vs_1():
    for p, r in ((9, 10), (0, 1), (1, 2), (4, 5)):
        assert not ok("death_count", p, r, P.P2)
        assert not ok("death_count", p, r, P.P3), (p, r)               # corrected default: small counts need equality
    assert ok("death_count", 9, 10, P.V2_COMPAT) and ok("death_count", 0, 1, P.V2_COMPAT)   # e2e_v2 behaviour reproducible via flag
    # the original e2e_v2 really accepts them (documents the defect)
    assert V2._match("death_count", V2._key("death_count", 9, True), V2._key("death_count", 10, True), True)
    assert V2._match("death_count", V2._key("death_count", 0, True), V2._key("death_count", 1, True), True)


def test_relative_tolerance_only_for_large_counts():
    assert ok("death_count", 105, 100, P.P3) and not ok("death_count", 105, 100, P.P2)
    assert ok("death_count", 19, 20, P.P3) and not ok("death_count", 17, 20, P.P3)
    assert not ok("death_count", 120, 100, P.P3)


def test_relaxed_rule_ids_are_attributable():
    r = m("death_count", 105, 100, P.P3)
    assert r == [(0, 0, "R_NUM_REL10")]
    assert m("death_count", 100, 100, P.P3)[0][2] is None               # strict match carries no rule
    ctr = score([ev("a", "accident", 0, {"death_count": [105]})], [ev("a", "accident", 0, {"death_count": [100]})], P.P3)
    assert ctr["rule.R_NUM_REL10.all"] == 1 and ctr["f.death_count.tp"] == 1
    assert score([ev("a", "accident", 0, {"death_count": [105]})], [ev("a", "accident", 0, {"death_count": [100]})], P.P2)["f.death_count.tp"] == 0


def test_each_relaxed_rule_is_individually_toggleable():
    only = lambda rule: P.ProtoConfig("x", rules=(rule,))  # noqa: E731
    assert ok("death_count", 105, 100, only("R_NUM_REL10")) and not ok("death_count", 105, 100, only("R_CAT_SUBSET"))
    assert ok("crop_name", "rice", "Boro paddy", only("R_CAT_SUBSET")) and not ok("crop_name", "rice", "Boro paddy", only("R_NUM_REL10"))


def test_categorical_overlap_via_shared_generic_token_rejected_by_default():
    # 'paddy' -> rice makes {aman, rice} and {boro, rice} overlap: different seasons accepted by e2e_v2 only
    assert not ok("crop_name", "Aman paddy", "Boro paddy", P.P3)
    assert ok("crop_name", "Aman paddy", "Boro paddy", P.V2_COMPAT)
    assert V2._match("crop_name", V2._key("crop_name", "Aman paddy", True), V2._key("crop_name", "Boro paddy", True), True)
    # hypernym (subset) is a documented, separately attributable rule
    assert m("crop_name", "ধান", "Aman paddy", P.P3) == [(0, 0, "R_CAT_SUBSET")]
    assert not ok("crop_name", "ধান", "Aman paddy", P.P2)


def test_stop_tokens_do_not_create_categorical_matches():
    assert ok("vehicles_involved", "bus of the company", "truck of the company", P.V2_COMPAT)      # defect reproduced under flag
    assert not ok("vehicles_involved", "bus of the company", "truck of the company", P.P3)


# ------------------------------------------------------------------ numbers / units ---------------------------------------
def test_bangla_digits_number_words_lakh_crore():
    c = P.P2
    assert P.parse_number_strict("৩", c) == 3 and P.parse_number_strict("১,২০০", c) == 1200
    assert P.parse_number_strict("২ লাখ", c) == 200000 == P.parse_number_strict("200,000", c)
    assert P.parse_number_strict("5 crore", c) == 5e7 and P.parse_number_strict("তিন", c) == 3
    assert P.parse_number_strict("twenty five", c) == 25                  # e2e_v2 returns 20
    assert V2.parse_number("twenty five") == 20
    assert ok("death_count", "৩ জন", 3, P.P2) and ok("death_count", "তিন", 3, P.P2)
    assert ok("affected_count", "২ লাখ", 200000, P.P2)


def test_ambiguous_numeric_strings_are_not_numbers():
    c = P.P2
    assert P.parse_number_strict("17-year-old", c) is None and V2.parse_number("17-year-old") == 17   # age is not a count
    assert P.parse_number_strict("3 or 4", c) is None
    assert P.parse_number_strict("a bus", c) is None and V2.parse_number("a bus") == 1                # 'a' is not a number word
    assert not ok("death_count", "17-year-old", 17, P.P2)
    assert ok("death_count", "17-year-old", 17, P.ProtoConfig("c", v2_numeric_parse=True))


def test_units_and_unit_category():
    assert ok("yield_value", "২০ টন", 20, P.P2)
    ref_ex = {"yield_unit": "lakh tonnes"}
    pu = P.make_units("yield_value", ["20 lakh tonnes"], P.P2)
    ru = P.make_units("yield_value", [20], P.P2, ref_ex)
    assert P.match_units("yield_value", pu, ru, P.P2)[0]
    assert not P.match_units("yield_value", P.make_units("yield_value", ["20 hectares"], P.P2), P.make_units("yield_value", [20], P.P2, {"yield_unit": "tonnes"}), P.P2)[0]
    assert P.parse_qty("10 maund", None, P.P2)[0] == pytest.approx(0.373)
    assert P.parse_qty(4, "tonnes per hectare", P.P2)[1] == "rate"


def test_unicode_normalization_zwj_zwnj_nfc_virama():
    c = P.P2
    assert P.n_text("র\u200d্যাব", True) == P.n_text("র্যাব", True)          # ZWJ variants collapse
    assert P.n_text("\u09a1\u09bc", True) == P.n_text("\u09dc", True)        # NFC: ড় composed vs decomposed
    assert P.n_text("ক্ষ", True) != P.n_text("কষ", True)                      # virama is NEVER dropped (conjunct != two letters)
    assert P.n_text("  ঢাকা\u00a0 ", True) == "ঢাকা" and P.n_text("DHAKA.", True) == "dhaka"
    assert ok("crime_subtype", "হত্যা\u200c", "Murder ", c)


def test_cross_language_vocabulary_and_english_plurals():
    assert ok("crime_subtype", "হত্যা", "murder", P.P2) and ok("vehicles_involved", "trucks", "truck", P.P2)
    assert ok("vehicles_involved", "buses", "বাস", P.P2) and not ok("vehicles_involved", "bus", "truck", P.P3)
    off = P.ProtoConfig("o", xlang=False)
    assert not ok("crime_subtype", "হত্যা", "murder", off)


# ------------------------------------------------------------------ locations -----------------------------------------------
def test_location_ambiguity_not_accepted_by_default():
    # 'Rajpur' is a name shared by several districts; a popularity pick would hit Lalmonirhat
    key = P.strict_geo().key("Rajpur", P.P3)[0]
    assert len(key.cands) > 1 and key.ent is None
    assert not ok("location", "Rajpur", "Lalmonirhat", P.P3)
    assert ok("location", "Rajpur", "Lalmonirhat", P.V2_COMPAT)             # R_GEO_AMBIG reproduces the e2e_v2 acceptance
    assert V2.geo_match(V2.resolve_cached("Rajpur"), V2.resolve_cached("Lalmonirhat"))
    assert m("location", "Rajpur", "Lalmonirhat", P.V2_COMPAT)[0][2] in ("R_GEO_AMBIG", "R_GEO_V2LEGACY")


def test_division_vs_district_and_different_districts():
    assert not ok("location", "Dhaka Division", "Dhaka", P.P3)               # level change is not a match
    assert not ok("location", "Gazipur", "Dhaka", P.P3)
    assert not ok("location", "Dhaka", "Chittagong", P.V2_COMPAT)


def test_district_containment_is_a_separate_relaxed_rule():
    assert not ok("location", "Gowainghat", "Sylhet", P.P2)
    assert m("location", "Gowainghat", "Sylhet", P.P3) == [(0, 0, "R_GEO_DISTRICT")]
    assert not ok("location", "Gowainghat", "Rangamati", P.P3)


def test_bangla_english_location_strict_via_gazetteer_entity():
    assert ok("location", "কুষ্টিয়ায়", "Kushtia", P.P2) and ok("location", "ঢাকা", "Dhaka", P.P2)
    assert not ok("location", "কুষ্টিয়ায়", "Kushtia", P.ProtoConfig("n", xlang=False, gazetteer=False))
    assert not ok("location", "Dhaka", "Dhaka Division", P.P2)


def test_skeleton_rule_rejects_distinct_exact_entities():
    # Chandpura (a village) and Chandpur (a district) share a consonant skeleton but are different gazetteer entities
    assert not ok("location", "Chandpura", "Chandpur", P.P3)
    assert not ok("location", "Chandpura", "Chandpur", P.ProtoConfig("s", rules=("R_GEO_SKEL",)))


def test_multi_part_reference_is_scored_per_segment():
    P_ = P.make_units("location", ["সাভারে", "ঢাকা"], P.P2)
    R_ = P.make_units("location", ["Savar, Dhaka"], P.P2)
    assert len(R_) == 2
    assert len(P.match_units("location", P_, R_, P.P2)[0]) >= 1


# ------------------------------------------------------------------ missing values / denominators -----------------------------
def test_null_vs_zero():
    r0 = ev("a", "accident", 0, {"death_count": [0]})
    rn = ev("a", "accident", 0, {})
    p0 = ev("a", "accident", 0, {"death_count": [0]})
    pn = ev("a", "accident", 0, {})
    c = score([p0], [r0], P.P2)
    assert c["f.death_count.tp"] == 1 and c["f.death_count.ref"] == 1                        # 0 == 0 is a real match
    c = score([pn], [r0], P.P2)
    assert c["f.death_count.tp"] == 0 and c["f.death_count.ref"] == 1 and c["f.death_count.ref_missing"] == 1   # unknown != 0
    c = score([p0], [rn], P.P2)
    assert c["f.death_count.pred"] == 1 and c["f.death_count.ref"] == 0 and c["f.death_count.tp"] == 0         # pred 0 vs null: FP
    assert c["nz.death_count.ref_null_pred_zero"] == 1
    assert not ok("death_count", 0, 1, P.P3) and not ok("death_count", 1, 0, P.P3)


def test_none_nan_and_bad_strings_are_dropped():
    assert V2.clean_values([None, float("nan"), "None", "", 0, "0"]) == [0, "0"]


def test_unsupported_and_excluded_relations():
    p = ev("a", "accident", 0, {}, rels=[("OCCURRED_ON", "Monday"), ("INVOLVES_PERSON", "x"), ("HAS_DEATH_COUNT", "3")])
    r = ev("a", "accident", 0, {"death_count": [3]})
    c = score([p], [r], P.P2)
    assert c["excl_pred_rel.OCCURRED_ON"] == 1 and c["excl_pred_rel.INVOLVES_PERSON"] == 1
    assert c["r.HAS_DEATH_COUNT.tp"] == 1 and c["r.HAS_DEATH_COUNT.pred"] == 1
    assert "OCCURRED_ON" in P.EXCLUDED_REL and "OCCURRED_ON" not in P.COMPARABLE_REL


def test_relation_without_reference_counterpart_is_false_positive_and_head_is_ignored():
    p = ev("a", "disaster", 0, {}, rels=[("HAS_DISASTER_TYPE", "flood")])
    c = score([p], [ev("a", "disaster", 0, {})], P.P2)
    assert c["r.HAS_DISASTER_TYPE.pred"] == 1 and c["r.HAS_DISASTER_TYPE.tp"] == 0
    # relations are scored on (relation, tail) only: a reversed head/tail would need tail == value to count
    p2 = ev("a", "disaster", 0, {}, rels=[("HAS_DISASTER_TYPE", "Sylhet")])
    assert score([p2], [ev("a", "disaster", 0, {"disaster_subtype": ["flood"]})], P.P2)["r.HAS_DISASTER_TYPE.tp"] == 0


def test_metric_denominators_and_crop_report_separate():
    refs = [ev("a", "accident", 0, {"death_count": [3, 4]}), ev("a", "crop_report", 1, {"crop_name": ["jute"]}), ev("b", "crime", 0, {"crime_subtype": ["murder"]})]
    preds = [ev("a", "accident", 0, {"death_count": [3]}), ev("b", "unknown", 0, {})]
    per = {"a": score(preds[:1], refs[:2], P.P2), "b": score(preds[1:], refs[2:], P.P2)}
    rows = P.evaluate_counters(per, P.metrics_proto, P.P2, B=0)
    g = {(r["metric"], r["scope"]): r for r in rows}
    assert g[("field_match_rate", "headline_fields_micro")]["denominator"] == 4      # all reference values incl. unmatched events (2 deaths, jute, murder)
    assert g[("field_match_rate", "headline_fields_micro")]["numerator"] == 1
    assert g[("event_detection_recall", "all")]["numerator"] == 2 and g[("event_detection_recall", "all")]["denominator"] == 3
    assert g[("unsupported_prediction_rate", "pred_type=unknown")]["value"] == pytest.approx(0.5)
    assert g[("unsupported_reference_rate", "ref_type=crop_report")]["numerator"] == 1
    assert ("type_recall", "class:crop_report(unsupported)") in g and ("type_recall", "class:accident") in g
    assert g[("type_micro_f1", "supported_classes")]["denominator"] == 2             # crop_report unmatched, 'unknown' vs crime aligned
    assert g[("event_detection_excl_unknown_precision", "all")]["denominator"] == 1


def test_location_preds_per_ref_and_coverage():
    refs = [ev("a", "accident", 0, {"location": ["Dhaka"]})]
    preds = [ev("a", "accident", 0, {"location": ["Dhaka", "Sylhet", "Khulna"]})]
    rows = P.evaluate_counters({"a": score(preds, refs, P.P2)}, P.metrics_proto, P.P2, B=0)
    g = {(r["metric"], r["scope"]): r for r in rows}
    assert g[("location_preds_per_ref", "all")]["value"] == 3.0
    assert g[("location_precision", "all")]["value"] == pytest.approx(1 / 3) and g[("location_recall", "all")]["value"] == 1.0
    assert g[("field_coverage", "field:location")]["value"] == 1.0


# ------------------------------------------------------------------ protocol runs ------------------------------------------
def test_p0_reproduces_legacy_scoring_arithmetic_exactly():
    rows, _ = P.run_all(PRED, SILVER, ("P0_original",), B=0)
    g = {r["metric"]: r["value"] for r in rows}
    lg = V2.legacy_scoring(PRED, SILVER)
    assert round(g["type_accuracy"], 3) == lg["event_type_accuracy"]
    assert round(g["location_f1_exact"], 3) == lg["entity_f1"]["locations_exact"]
    assert round(g["relation_f1"], 3) == lg["relation_f1"] and round(g["field_match_rate"], 3) == lg["field_exact_match"]


def test_four_protocols_share_one_schema_and_order_on_synthetic_fixture():
    rows, _ = P.run_all(PRED, SILVER, tuple(P.PROTOCOLS), B=20, seed=3)
    assert {r["protocol"] for r in rows} == set(P.PROTOCOLS)
    for r in rows:
        assert set(r) == {"protocol", "metric", "scope", "value", "ci_lo", "ci_hi", "n", "numerator", "denominator", "notes"}
    g = {(r["protocol"], r["metric"], r["scope"]): r["value"] for r in rows}
    assert g[("P0_original", "field_match_rate", "all")] == 0.0                          # raw cross-language strings never match
    assert g[("P1_strict_normalized", "field_match_rate", "headline_fields_micro")] == 1.0
    assert g[("P2_event_aligned_strict", "field_match_rate", "headline_fields_micro")] == 1.0
    assert g[("P3_relaxed", "event_detection_recall", "all")] == 1.0


def test_bootstrap_is_seeded_and_ci_brackets_point_estimate():
    r1, _ = P.run_all(PRED, SILVER, ("P2_event_aligned_strict",), B=1000, seed=13)
    r2, _ = P.run_all(PRED, SILVER, ("P2_event_aligned_strict",), B=1000, seed=13)
    assert [r["ci_lo"] for r in r1 if not math.isnan(r["ci_lo"])] == [r["ci_lo"] for r in r2 if not math.isnan(r["ci_lo"])]
    for r in r1:
        if not math.isnan(r["ci_lo"]):
            assert r["ci_lo"] <= r["value"] + 1e-9 <= r["ci_hi"] + 2e-9
    ids, keys, M = P.to_matrix(P.run_protocol(P.P2, *P.prepare(PRED, SILVER))[0])
    assert M.shape[0] == 2 and "f.death_count.tp" in keys


def test_v2_compat_preset_reproduces_defects_while_default_does_not():
    refs = [ev("a", "accident", 0, {"death_count": [10], "location": ["Lalmonirhat"]})]
    preds = [ev("a", "accident", 0, {"death_count": [9], "location": ["Rajpur"]})]
    assert score(preds, refs, P.P3)["f.death_count.tp"] == 0 and score(preds, refs, P.V2_COMPAT)["f.death_count.tp"] == 1
    assert score(preds, refs, P.P3)["f.location.tp"] == 0 and score(preds, refs, P.V2_COMPAT)["f.location.tp"] == 1


def test_cli_writes_long_csv(tmp_path):
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in PRED), encoding="utf-8")
    (tmp_path / "s.jsonl").write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in SILVER), encoding="utf-8")
    assert P.main(["--predictions", str(tmp_path / "p.jsonl"), "--silver", str(tmp_path / "s.jsonl"), "--out", str(tmp_path), "--bootstrap", "5",
                   "--protocols", "P0_original,P3_relaxed,V2_REPLAY"]) == 0
    head = (tmp_path / "12_STRICT_RELAXED_EVALUATION.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head == "protocol,metric,scope,value,ci_lo,ci_hi,n,numerator,denominator,notes"


def test_v2_headline_named_exact_is_the_relaxed_variant():
    """Reporting defect (e2e_v2.py:548,883): key 'field_exact_match' of the default headline is the RELAXED value."""
    silver = [{"article_id": "z1", "event_index": 0, "event_type": "accident", "death_count": 100, "location_text": "Dhaka", "summary": "s", "evidence_spans": [{"text": "t"}]}]
    pred = [{"event_id": "e", "article_id": "z1", "event_type": "accident", "locations": ["Dhaka"], "attributes": {"deaths": 105}, "relations": [], "evidence_sentences": ["t"]}]
    res = V2.evaluate(pred, silver, n_boot=0)
    assert res["headline"]["variant"] == "relaxed" and res["headline"]["field_exact_match"] == 1.0
    assert res["fields"]["exact"]["micro_accuracy_on_refs"] == 0.0
    rows, _ = P.run_all(pred, silver, ("P2_event_aligned_strict", "P3_relaxed"), B=0)
    g = {(r["protocol"], r["metric"], r["scope"]): r["value"] for r in rows}
    assert g[("P2_event_aligned_strict", "field_match_rate", "headline_fields_micro")] == 0.0
    assert g[("P3_relaxed", "field_match_rate", "headline_fields_micro")] == 1.0         # via R_NUM_REL10 (105 vs 100), attributable
