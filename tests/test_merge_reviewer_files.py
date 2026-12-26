"""End-to-end test of build_reviewer_files -> reviewer entry -> merge_reviewer_files -> validate_evaluator.

EVERYTHING HERE IS SYNTHETIC: invented case text and scripted 'judgments' that stand in for files a human would
fill. They are test fixtures, not evaluator-validation evidence.
"""
from __future__ import annotations

import csv
import json

import pytest

from ml.evaluation import build_reviewer_files as BR
from ml.evaluation import merge_reviewer_files as MR
from ml.evaluation import validate_evaluator as VE

N = 12


def _cases():
    return [{"case_id": f"SYN{i:03d}", "article_id": f"synart{i}", "item_type": "paired", "field": "death_count",
             "context_title": f"SYNTHETIC title {i}", "context_text": f"SYNTHETIC text {i}", "snippet_pred": "", "snippet_ref_evidence": "",
             "predicted_value": str(i), "reference_value": str(i), "other_reference_events": ""} for i in range(N)]


def _key():
    rows = []
    for i in range(N):
        rows.append({"case_id": f"SYN{i:03d}", "article_id": f"synart{i}", "stratum": "EX" if i < 6 else "RJ", "scope": "field",
                     "field": "death_count", "item_type": "paired", "evaluator_decision_P3": "accept_strict" if i < 6 else "reject",
                     "rule_id": "", "v2_decision": "accept" if i < 8 else "reject", "N_h": 20, "n_h": 6, "inclusion_prob": 0.3})
    return rows


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fill(path, mapping_rev, truth, reviewer_id, out):
    """SYNTHETIC reviewer: scripted by original case id."""
    rows = _read(path)
    for r in rows:
        r["reviewer_id"] = reviewer_id
        r["judgment"] = truth[mapping_rev["opaque_to_case_id"][r["reviewer_case_id"]]]
        r["timestamp_utc"] = "2000-01-01T00:00:00Z"
    _write(out, rows)


@pytest.fixture()
def built(tmp_path):
    cases = _cases()
    m = BR.build(cases, tmp_path / "rev", seeds={"A": 1, "B": 2})
    _write(tmp_path / "key.csv", _key())
    _write(tmp_path / "cases.csv", cases)
    return tmp_path, m


TRUTH_A = {f"SYN{i:03d}": ("CSM" if i < 7 else "IMP") for i in range(N)}
TRUTH_B = {**TRUTH_A, "SYN002": "IM", "SYN009": "IRL"}


def test_reviewer_files_blinded_independent_and_complete(built):
    tmp, m = built
    ra, rb = _read(tmp / "rev/reviewer_A_cases.csv"), _read(tmp / "rev/reviewer_B_cases.csv")
    assert len(ra) == len(rb) == N
    ida, idb = [r["reviewer_case_id"] for r in ra], [r["reviewer_case_id"] for r in rb]
    assert not set(ida) & set(idb)                       # independent opaque ids
    assert all(i.startswith("A-") for i in ida) and all(i.startswith("B-") for i in idb)
    oa = m["reviewers"]["A"]["row_order_case_ids"]
    ob = m["reviewers"]["B"]["row_order_case_ids"]
    assert sorted(oa) == sorted(ob) == sorted(c["case_id"] for c in _cases()) and oa != ob   # same cases, different orders
    for rows in (ra, rb):
        for r in rows:
            assert "case_id" not in r and "article_id" not in r
            assert not any(r[k] for k in BR.ENTRY_COLUMNS)  # nothing pre-filled
    text = (tmp / "rev/reviewer_A_cases.csv").read_text(encoding="utf-8")
    assert "SYN0" not in text.replace("SYNTHETIC", "")     # original ids absent


def test_end_to_end_chain_with_validate_evaluator(built):
    tmp, m = built
    _fill(tmp / "rev/reviewer_A_cases.csv", m["reviewers"]["A"], TRUTH_A, "syn_a", tmp / "A_done.csv")
    _fill(tmp / "rev/reviewer_B_cases.csv", m["reviewers"]["B"], TRUTH_B, "syn_b", tmp / "B_done.csv")
    rep = MR.merge(tmp / "rev/reviewer_id_mapping_PRIVATE.json", tmp / "A_done.csv", tmp / "B_done.csv", tmp / "merged", tmp / "cases.csv")
    assert rep["status"] == "MERGED" and rep["n_disagreements"] == 2
    # without adjudication validate_evaluator withholds matcher metrics
    out = tmp / "r0.json"
    VE.main(["--key", str(tmp / "key.csv"), "--reviewer-a", str(tmp / "merged/reviewer_A.csv"),
             "--reviewer-b", str(tmp / "merged/reviewer_B.csv"), "--out", str(out), "--bootstrap", "20", "--seed", "1"])
    assert json.loads(out.read_text())["status"] == "PENDING_ADJUDICATION"
    # SYNTHETIC adjudicator fills the queue
    q = _read(tmp / "merged/adjudication_queue.csv")
    assert {r["case_id"] for r in q} == {"SYN002", "SYN009"} and "SYNTHETIC text" in q[0]["context_text"]
    for r in q:
        r["final_judgment"], r["adjudicator_id"] = "CSM" if r["case_id"] == "SYN002" else "IMP", "syn_c"
    _write(tmp / "merged/adjudication_queue.csv", q)
    s = MR.adjudicate(tmp / "merged/adjudication_queue.csv", tmp / "merged", tmp / "merged/adjudicated.csv")
    assert s == {"n": N, "adjudicated": 2}
    out = tmp / "r1.json"
    VE.main(["--key", str(tmp / "key.csv"), "--reviewer-a", str(tmp / "merged/reviewer_A.csv"),
             "--reviewer-b", str(tmp / "merged/reviewer_B.csv"), "--adjudicated", str(tmp / "merged/adjudicated.csv"),
             "--out", str(out), "--bootstrap", "20", "--seed", "1", "--label", "SYNTHETIC"])
    res = json.loads(out.read_text())
    assert res["status"] == "HUMAN_VALIDATED" and res["label"] == "SYNTHETIC" and res["judged_cases"] == N
    assert res["inter_annotator_agreement_before_adjudication"]["n_both_judged"] == N
    assert abs(res["inter_annotator_agreement_before_adjudication"]["raw_agreement_6class"] - 10 / 12) < 1e-9
    # mapping really joins back to the right cases: SYN000 is CSM for both and evaluator accepts -> counted as TP
    assert res["matcher_P3_corrected"]["unweighted"]["weighted_tp"] == 6.0


def test_merge_refuses_bad_inputs(built):
    tmp, m = built
    _fill(tmp / "rev/reviewer_A_cases.csv", m["reviewers"]["A"], TRUTH_A, "syn_a", tmp / "A_done.csv")
    _fill(tmp / "rev/reviewer_B_cases.csv", m["reviewers"]["B"], TRUTH_B, "syn_a", tmp / "B_same_id.csv")
    with pytest.raises(MR.MergeError, match="not independent"):
        MR.merge(tmp / "rev/reviewer_id_mapping_PRIVATE.json", tmp / "A_done.csv", tmp / "B_same_id.csv", tmp / "m1")
    # reviewer B file handed to slot A: ids unknown for A
    _fill(tmp / "rev/reviewer_B_cases.csv", m["reviewers"]["B"], TRUTH_B, "syn_b", tmp / "B_done.csv")
    with pytest.raises(MR.MergeError, match="unknown reviewer_case_id"):
        MR.merge(tmp / "rev/reviewer_id_mapping_PRIVATE.json", tmp / "B_done.csv", tmp / "A_done.csv", tmp / "m2")
    # blank judgments + invalid code
    rows = _read(tmp / "B_done.csv")
    rows[0]["judgment"] = ""
    rows[1]["judgment"] = "MAYBE"
    _write(tmp / "B_bad.csv", rows)
    with pytest.raises(MR.MergeError) as e:
        MR.merge(tmp / "rev/reviewer_id_mapping_PRIVATE.json", tmp / "A_done.csv", tmp / "B_bad.csv", tmp / "m3")
    assert "blank" in str(e.value) and "invalid judgment codes" in str(e.value)
    # incomplete allowed explicitly; blank stays blank (never filled)
    rep = MR.merge(tmp / "rev/reviewer_id_mapping_PRIVATE.json", tmp / "A_done.csv", tmp / "B_done.csv", tmp / "m4", require_complete=False)
    assert rep["status"] == "MERGED"


def test_adjudicator_must_be_third_person_and_complete(built):
    tmp, m = built
    _fill(tmp / "rev/reviewer_A_cases.csv", m["reviewers"]["A"], TRUTH_A, "syn_a", tmp / "A_done.csv")
    _fill(tmp / "rev/reviewer_B_cases.csv", m["reviewers"]["B"], TRUTH_B, "syn_b", tmp / "B_done.csv")
    MR.merge(tmp / "rev/reviewer_id_mapping_PRIVATE.json", tmp / "A_done.csv", tmp / "B_done.csv", tmp / "merged")
    qp = tmp / "merged/adjudication_queue.csv"
    with pytest.raises(MR.MergeError, match="without a valid final_judgment"):
        MR.adjudicate(qp, tmp / "merged", tmp / "adj.csv")
    q = _read(qp)
    for r in q:
        r["final_judgment"], r["adjudicator_id"] = "IM", "syn_a"
    _write(qp, q)
    with pytest.raises(MR.MergeError, match="must not be reviewer A or B"):
        MR.adjudicate(qp, tmp / "merged", tmp / "adj.csv")


def test_cli_exit_codes(built, capsys):
    tmp, m = built
    _fill(tmp / "rev/reviewer_A_cases.csv", m["reviewers"]["A"], TRUTH_A, "syn_a", tmp / "A_done.csv")
    _fill(tmp / "rev/reviewer_B_cases.csv", m["reviewers"]["B"], TRUTH_B, "syn_b", tmp / "B_done.csv")
    base = ["merge", "--mapping", str(tmp / "rev/reviewer_id_mapping_PRIVATE.json"), "--out-dir", str(tmp / "cli")]
    assert MR.main(base + ["--reviewer-a", str(tmp / "A_done.csv"), "--reviewer-b", str(tmp / "B_done.csv")]) == 0
    assert MR.main(base + ["--reviewer-a", str(tmp / "B_done.csv"), "--reviewer-b", str(tmp / "A_done.csv")]) == 1
