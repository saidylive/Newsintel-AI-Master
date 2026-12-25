"""Tests for ml.evaluation.baselines — SYNTHETIC fixtures only (numbers are not NewsIntel results)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ml.evaluation import baselines as bl


def test_bm25_matches_hand_computation():
    corpus = [["a", "b", "b"], ["b", "c"], ["c", "d", "d", "d"]]
    bm = bl.BM25(corpus, k1=1.5, b=0.75)
    # N=3, df(b)=2 -> idf = ln(1 + (3-2+0.5)/(2+0.5)) = ln(1.6); avgdl = 3
    idf_b = math.log(1 + 1.5 / 2.5)
    assert bm.idf("b") == pytest.approx(idf_b)
    # doc0: tf(b)=2, dl=3 -> norm = 1.5*(0.25 + 0.75*3/3) = 1.5 ; score = idf*2*2.5/(2+1.5)
    assert bm.score(["b"], 0) == pytest.approx(idf_b * 2 * 2.5 / 3.5)
    # doc1: tf=1, dl=2 -> norm = 1.5*(0.25+0.75*2/3) = 1.125 ; score = idf*2.5/2.125
    assert bm.score(["b"], 1) == pytest.approx(idf_b * 2.5 / 2.125)
    assert bm.score(["zzz"], 0) == 0.0
    assert bm.scores(["b"]).tolist()[2] == 0.0


def test_ratio_and_prf_counts():
    m = bl.prf_counts([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == {"num": 2, "den": 3, "value": 2 / 3}
    assert m["f1"]["num"] == 4 and m["f1"]["den"] == 6
    assert bl.ratio(0, 0)["value"] is None


def test_bootstrap_is_seeded_and_brackets_point():
    pred = np.array([1, 0, 1, 1, 0, 1, 0, 1] * 5)
    truth = np.array([1, 0, 0, 1, 0, 1, 1, 1] * 5)
    f = bl.f1_stat(pred, truth)
    a = bl.bootstrap_ci(f, len(pred), n_boot=200, seed=3)
    b = bl.bootstrap_ci(f, len(pred), n_boot=200, seed=3)
    assert a == b and a["lo"] <= a["point"] <= a["hi"]
    g = bl.bootstrap_ci(f, len(pred), n_boot=50, seed=3, groups=np.repeat(np.arange(10), 4))
    assert g["resampled"] == "groups"


def test_language_detector():
    assert bl.detect_language("সড়ক দুর্ঘটনায় নিহত") == "bn"
    assert bl.detect_language("Bus crash kills five") == "en"
    assert bl.detect_language("1234 ...") == "unk"


def test_rule_detector_on_synthetic_texts():
    texts = ["A bus crash killed five people on the highway",       # accident (en)
             "সড়ক দুর্ঘটনায় নিহত ৫ জন",                              # accident (bn)
             "The minister attended a ceremony in Dhaka",            # none
             "Floods and a cyclone hit the coast"]                   # disaster
    rel = [1, 1, 0, 1]
    res = bl.evaluate_rule_detector(texts, relevance=rel, type_labels={"accident": [1, 1, 0, 0]},
                                    n_boot=20)
    r = res["relevance"]["all"]
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (3, 0, 0, 1)
    assert set(res["relevance"]) >= {"all", "en", "bn", "f1_ci"}
    assert res["relevance"]["bn"]["tp"] == 1 and res["per_type"]["accident"]["all"]["tp"] == 2


def test_evidence_retrieval_bm25_ranks_gold_first():
    rows = []
    for a, (tgt, gold) in enumerate([("flood dhaka", "Heavy flood hit dhaka on sunday"),
                                     ("bus crash", "A bus crash near savar killed three")]):
        rows += [{"article_id": f"a{a}", "target": tgt, "sentence": "The weather was mild today and calm",
                  "label": 0},
                 {"article_id": f"a{a}", "target": tgt, "sentence": gold, "label": 1},
                 {"article_id": f"a{a}", "target": tgt, "sentence": "Officials said nothing further", "label": 0}]
    res = bl.evaluate_evidence_retrieval(pd.DataFrame(rows), n_boot=20)
    b = res["bm25"]
    assert b["units"] == 2 and b["hit@1"]["num"] == 2 and b["hit@1"]["den"] == 2
    assert b["mrr"]["value"] == 1.0 and b["precision@3"] == {"num": 2, "den": 6, "value": 2 / 6}
    assert "random" in res


def test_rank_units_skips_units_without_gold():
    r = bl.rank_units([(np.array([.9, .1]), np.array([0, 0])), (np.array([.2, .8]), np.array([1, 0]))],
                      ks=(1,), n_boot=10)
    assert r["units"] == 1 and r["units_without_gold"] == 1 and r["hit@1"]["value"] == 0.0
    assert r["mrr"]["value"] == 1.0 / 2


def _evidence_df(n_art=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_art):
        t = ["accident", "crime"][a % 2]
        word = {"accident": "crash", "crime": "arrested"}[t]
        for s in range(5):
            pos = s == 1
            sent = (f"police said the {word} left victims in town{a}" if pos
                    else f"filler sentence {rng.integers(0, 50)} about weather{s} in town{a}")
            rows.append({"article_id": f"a{a}", "sentence": sent, "label": int(pos),
                         "target": f"{t} {word}", "target_type": t})
    return pd.DataFrame(rows)


def test_conditioned_vs_unconditioned_share_identical_split():
    df = _evidence_df()
    res = bl.fit_evidence_classifiers(df, n_boot=30)
    assert res["split"]["group_overlap"] == 0 and res["split"]["same_split_for_both_variants"]
    u, c = res["variants"]["unconditioned"], res["variants"]["target_conditioned"]
    assert u["n"] == c["n"] == res["split"]["test_rows"]
    assert u["positives"] == c["positives"]
    assert "paired_f1_diff_conditioned_minus_unconditioned" in res
    assert c["f1"]["value"] >= u["f1"]["value"] - 1e-9     # lexical target signal can only help here
    nt = bl.fit_evidence_classifiers(df.drop(columns=["target", "target_type"]), n_boot=10)
    assert nt["variants"]["target_conditioned"]["status"] == "NOT_RUN"


def test_oracle_harness_bounds_error():
    gold_ents = {("dhaka", "LOC"), ("bus", "VEH")}
    gold_rels = {("bus", "occurred_in", "dhaka")}
    ex = [bl.OracleExample("1", ["noise", "Bus crash in Dhaka", "more noise"], [1], gold_ents, gold_rels)]

    def selector(e):            # picks the WRONG sentence
        return [0]

    def extractor(e, sents, gold_entities):
        ents = set(gold_entities) if gold_entities is not None else (
            gold_ents if any("Dhaka" in s for s in sents) else set())
        rels = gold_rels if ents == gold_ents else set()
        return {"entities": ents, "relations": rels}

    res = bl.run_oracle_ablation(ex, selector, extractor, n_boot=10)
    c = res["conditions"]
    assert c["predicted"]["entities"]["f1"]["value"] == 0.0
    assert c["oracle_evidence"]["entities"]["f1"]["value"] == 1.0
    assert c["oracle_entities"]["relations"]["f1"]["value"] == 1.0
    assert res["evidence_selection"]["recall"] == {"num": 0, "den": 1, "value": 0.0}
    assert res["headroom"]["oracle_evidence"]["entities"] == 1.0


def test_threshold_sweep_counts():
    s = [0.9, 0.8, 0.4, 0.3]
    y = [1, 0, 1, 0]
    rows = bl.threshold_sweep(s, y, thresholds=[0.5, 0.0])
    assert rows[0]["precision"] == {"num": 1, "den": 2, "value": 0.5}
    assert rows[0]["flagged"] == {"num": 2, "den": 4, "value": 0.5}
    assert rows[1]["recall"]["value"] == 1.0


def test_risk_coverage_and_aurc_hand_computed():
    pts = bl.risk_coverage([0.9, 0.8, 0.7, 0.6], [1, 1, 0, 1])
    assert [p["coverage"]["value"] for p in pts] == [0.25, 0.5, 0.75, 1.0]
    assert [p["risk"]["value"] for p in pts] == [0.0, 0.0, 1 / 3, 0.25]
    a = bl.aurc(pts)
    assert a["area"] == pytest.approx(11 / 96) and a["coverage_span"] == pytest.approx(0.75)
    assert a["mean_risk"] == pytest.approx(11 / 96 / 0.75)


def test_ties_collapse_into_one_point():
    pts = bl.risk_coverage([0.5, 0.5, 0.5], [1, 0, 1])
    assert len(pts) == 1 and pts[0]["coverage"]["value"] == 1.0


def test_abstention_band():
    p = np.array([0.95, 0.55, 0.45, 0.05])
    y = np.array([1, 0, 1, 0])
    rows = bl.abstention_band_sweep(p, y, widths=(0.0, 0.2))
    assert rows[0]["answered"]["value"] == 1.0 and rows[0]["abstained"] == 0
    assert rows[1]["answered"] == {"num": 2, "den": 4, "value": 0.5}
    assert rows[1]["abstained_true_positives"] == 1
    assert rows[1]["precision"]["value"] == 1.0


def test_cli_sweep(tmp_path):
    pd.DataFrame({"p": [0.9, 0.2, 0.6, 0.4], "y": [1, 0, 1, 0]}).to_csv(tmp_path / "s.csv", index=False)
    assert bl.main(["sweep", "--data", str(tmp_path / "s.csv"), "--score-col", "p", "--label-col", "y",
                    "--out", str(tmp_path / "o.json")]) == 0
    assert (tmp_path / "o.json").read_text().count("aurc") == 1
