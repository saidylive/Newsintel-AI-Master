"""Tests for ml.evaluation.validate_evaluator -- ALL JUDGMENTS HERE ARE SYNTHETIC (label SYNTHETIC); no human data exists yet."""
from __future__ import annotations

import csv
import json
import math

import pytest

from ml.evaluation import validate_evaluator as VE


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_key():
    """SYNTHETIC key: 10 accepted (strict x4, relaxed R_GEO_DISTRICT x6), 10 rejected, 2 unpaired, 2 event items."""
    rows = []
    def add(cid, stratum, dec, rule="", v2="", itype="paired", pi=0.5, N=20, n=10):
        rows.append({"case_id": cid, "article_id": "a" + cid, "stratum": stratum, "scope": "field", "field": "location", "item_type": itype,
                     "evaluator_decision_P3": dec, "rule_id": rule, "v2_decision": v2, "N_h": N, "n_h": n, "inclusion_prob": pi})
    for i in range(4):
        add(f"S{i}", "EX", "accept_strict", v2="accept", pi=0.1)
    for i in range(6):
        add(f"R{i}", "RO:R_GEO_DISTRICT", "accept_relaxed", "R_GEO_DISTRICT", v2="accept", pi=0.5)
    for i in range(10):
        add(f"J{i}", "RJ", "reject", v2="accept" if i < 5 else "reject", pi=0.25)
    add("U0", "SR", "unpaired_pred", itype="unpaired", pi=0.01)
    add("U1", "MP", "unpaired_ref", itype="unpaired", pi=0.01)
    add("E0", "EV9", "aligned", itype="event", pi=0.2)
    add("E1", "EV6", "aligned", itype="event", pi=0.2)
    return rows


JA = {**{f"S{i}": "CSM" for i in range(4)}, **{f"R{i}": ("CSM" if i < 3 else "IM") for i in range(6)},
      **{f"J{i}": ("CSM" if i < 3 else "IM") for i in range(10)}, "U0": "IRL", "U1": "IMP", "E0": "CSM", "E1": "IEA"}


def setup(tmp_path, ja=JA, jb=None, adj=None):
    key = make_key()
    write_csv(tmp_path / "key.csv", key)
    out = {}
    for name, j in (("a", ja), ("b", jb), ("adj", adj)):
        if j is None:
            continue
        rows = [{"case_id": r["case_id"], "judgment": j.get(r["case_id"], "")} for r in key]
        write_csv(tmp_path / f"{name}.csv", rows)
        out[name] = str(tmp_path / f"{name}.csv")
    return str(tmp_path / "key.csv"), out


def test_awaiting_when_no_judgments(tmp_path):
    res = VE.run(None, None, None, None, "SYNTHETIC", 10, 1)
    assert res["status"] == "AWAITING_HUMAN_VALIDATION" and res["metrics"] is None and "validate_evaluator" in res["command_to_run_later"]
    key, f = setup(tmp_path, ja={})          # template with every judgment cell blank
    assert VE.run(key, f["a"], None, None, "SYNTHETIC", 10, 1)["status"] == "AWAITING_HUMAN_VALIDATION"
    out = tmp_path / "r.json"
    assert VE.main(["--out", str(out), "--label", "SYNTHETIC"]) == 0
    assert json.loads(out.read_text())["status"] == "AWAITING_HUMAN_VALIDATION"


def test_single_reviewer_is_provisional_and_metrics_match_hand_computation(tmp_path):
    key, f = setup(tmp_path)
    res = VE.run(key, f["a"], None, None, "SYNTHETIC", 200, 7)
    assert res["status"] == "SINGLE_REVIEWER_PROVISIONAL" and res["label"] == "SYNTHETIC"
    mt = res["matcher_P3_corrected"]
    u = mt["unweighted"]
    # paired items: accepted = 10 (4+6): human match 4+3 = 7 ; rejected = 10: human match 3
    assert mt["n_judged"] == 22                       # 20 paired + 2 event items
    # unweighted on paired+event: accepted 12 (incl. 2 aligned events), matches 8 (E0 CSM) ; rejected 10, matches 3
    assert u["acceptance_precision"] == pytest.approx(8 / 12)
    assert u["acceptance_recall"] == pytest.approx(8 / 11)
    assert u["false_acceptance_rate"] == pytest.approx(4 / 11)   # accepted & not match = 4 ; non-matches = 4 + 7 = 11
    assert u["false_rejection_rate"] == pytest.approx(3 / 11)
    assert u["agreement"] == pytest.approx((8 + 7) / 22)
    assert math.isfinite(u["cohen_kappa"]) and -1 <= u["cohen_kappa"] <= 1
    lo, hi = mt["unweighted_ci95"]["acceptance_precision"]
    assert lo <= u["acceptance_precision"] <= hi


def test_horvitz_thompson_weights_change_estimates(tmp_path):
    key, f = setup(tmp_path)
    mt = VE.run(key, f["a"], None, None, "SYNTHETIC", 0, 1)["matcher_P3_corrected"]
    w_s, w_r, w_j, w_e = 1 / .1, 1 / .5, 1 / .25, 1 / .2
    tp = 4 * w_s + 3 * w_r + 1 * w_e
    fp = 3 * w_r + 1 * w_e
    assert mt["ht_weighted"]["acceptance_precision"] == pytest.approx(tp / (tp + fp))
    assert mt["ht_weighted"]["acceptance_precision"] != pytest.approx(mt["unweighted"]["acceptance_precision"])
    fn = 3 * w_j
    assert mt["ht_weighted"]["acceptance_recall"] == pytest.approx(tp / (tp + fn))


def test_by_rule_category_and_v2_comparison(tmp_path):
    key, f = setup(tmp_path)
    res = VE.run(key, f["a"], None, None, "SYNTHETIC", 0, 1)
    br = res["matcher_P3_corrected"]["by_rule_category"]
    assert br["R_GEO_DISTRICT"]["n"] == 6 and br["R_GEO_DISTRICT"]["human_match_rate"] == pytest.approx(0.5)
    assert br["strict"]["agreement_with_human"] == 1.0 and "reject:RJ" in br
    v2 = res["matcher_e2e_v2_relaxed"]               
    # non-matches among paired items = R3-5 (3) + J3-9 (7) = 10; v2 accepts R3-5 and J3,J4 -> 5 false acceptances
    assert v2["n_judged"] == 20 and v2["unweighted"]["false_acceptance_rate"] == pytest.approx(5 / 10)


def test_ambiguous_excluded_and_reference_vs_matcher_errors_separated(tmp_path):
    ja = dict(JA)
    ja["J5"] = "AI"
    ja["J6"] = "IRL"                                  # rejected pair where the SILVER label is wrong -> not a matcher error
    key, f = setup(tmp_path, ja=ja)
    res = VE.run(key, f["a"], None, None, "SYNTHETIC", 0, 1)
    assert res["matcher_P3_corrected"]["n_judged"] == 21 and res["matcher_P3_corrected"]["n_excluded_ambiguous"] == 1
    rq = res["reference_vs_model_error"]
    assert rq["all_items"]["counts"]["IRL"] == 2 and rq["unpaired_items"]["counts"]["IMP"] == 1
    assert rq["all_items"]["share_incorrect_reference_label"] == pytest.approx(2 / rq["all_items"]["n_judged"])


def test_two_reviewers_agreement_before_adjudication_and_status(tmp_path):
    jb = dict(JA)
    for c in ("R0", "R1", "J0"):
        jb[c] = "IM" if JA[c] == "CSM" else "CSM"        # 3 disagreements
    key, f = setup(tmp_path, jb=jb)
    res = VE.run(key, f["a"], f["b"], None, "SYNTHETIC", 100, 3)
    assert res["status"] == "PENDING_ADJUDICATION" and res["metrics"] is None
    ia = res["inter_annotator_agreement_before_adjudication"]
    assert ia["n_both_judged"] == 24 and ia["raw_agreement_6class"] == pytest.approx(21 / 24)
    assert ia["cohen_kappa_6class"] == pytest.approx(VE.cohen_kappa([JA[k] for k in sorted(JA)], [jb[k] for k in sorted(JA)]))
    assert ia["krippendorff_alpha_nominal_6class"] < 1 and "matcher_P3_corrected" not in res
    key, f = setup(tmp_path, jb=jb, adj=JA)
    res = VE.run(key, f["a"], f["b"], f["adj"], "SYNTHETIC", 0, 3)
    assert res["status"] == "HUMAN_VALIDATED" and "matcher_P3_corrected" in res and "inter_annotator_agreement_before_adjudication" in res


def test_cohen_kappa_and_alpha_known_values():
    a = ["x"] * 5 + ["y"] * 5
    assert VE.cohen_kappa(a, a) == 1.0 and VE.krippendorff_alpha_nominal(a, a) == pytest.approx(1.0)
    b = ["x", "x", "x", "y", "y", "y", "y", "y", "x", "x"]
    po = 6 / 10
    assert VE.cohen_kappa(a, b) == pytest.approx((po - 0.5) / 0.5)
    assert VE.wilson(8, 10)[0] < 0.8 < VE.wilson(8, 10)[1]
    assert VE.norm_code("correct semantic match") == "CSM" and VE.norm_code("csm") == "CSM" and VE.norm_code("bogus") is None


def test_cli_roundtrip_json_is_valid(tmp_path):
    key, f = setup(tmp_path)
    out = tmp_path / "o.json"
    assert VE.main(["--key", key, "--reviewer-a", f["a"], "--out", str(out), "--bootstrap", "20", "--label", "SYNTHETIC"]) == 0
    d = json.loads(out.read_text())                    # no NaN literals -> strict JSON parse succeeds
    assert d["label"] == "SYNTHETIC" and d["status"] == "SINGLE_REVIEWER_PROVISIONAL"
