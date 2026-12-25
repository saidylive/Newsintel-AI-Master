"""Tests for ml.evaluation.audit_leakage — SYNTHETIC fixtures only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml.evaluation import audit_leakage as al

BASE = ("heavy rain flooded several low lying villages in the northern district on sunday and "
        "hundreds of families were moved to shelters while rescue teams distributed dry food ")


def _unique_text(i: int) -> str:
    return " ".join(f"w{i}x{j}" for j in range(40))


def _relevance_df(n=60):
    rows = [{"text": _unique_text(i), "label": i % 2} for i in range(n)]
    return pd.DataFrame(rows)


def _manual(df, test_rows):
    test = np.array(sorted(test_rows))
    train = np.array([i for i in range(len(df)) if i not in set(test_rows)])
    return {"train": train, "test": test}


def test_normalize_keeps_bengali_vowel_signs():
    s = "সাভার, দুর্ঘটনায়!"
    assert normalize_ok(s)


def normalize_ok(s):
    n = al.normalize_text(s)
    return "সাভার" in n and "!" not in n and "," not in n


def test_exact_duplicate_detected_across_splits():
    df = _relevance_df()
    df.loc[50, "text"] = df.loc[3, "text"].upper() + " !!"   # same after normalisation
    rep = al.audit(df, "relevance", splits=_manual(df, [50, 51, 52]), synthetic=True)
    c = rep["checks"]["exact_duplicates"]
    assert c["status"] == "FAIL" and c["counts"]["hash_groups_across_splits"] == 1
    assert "text" not in json.dumps(c["examples"]).lower().replace("text_", "")  # ids/hashes only


def test_near_duplicate_detected_and_distinct_not():
    df = _relevance_df()
    base = BASE * 3
    df.loc[1, "text"] = base + "alpha beta"
    df.loc[55, "text"] = base + "alpha gamma"          # 1 token differs -> Jaccard ~0.95
    rep = al.audit(df, "relevance", splits=_manual(df, [55, 56]), synthetic=True)
    c = rep["checks"]["near_duplicates"]
    assert c["status"] == "FAIL" and c["counts"]["pairs_cross_split"] == 1
    clean = al.audit(_relevance_df(), "relevance", splits=_manual(_relevance_df(), [55, 56]))
    assert clean["checks"]["near_duplicates"]["status"] == "PASS"


def test_prefilter_matches_brute_force_jaccard():
    rng = np.random.default_rng(0)
    vocab = [f"t{i}" for i in range(30)]
    docs = [" ".join(rng.choice(vocab, size=25)) for _ in range(40)]
    docs += [d + " extra" for d in docs[:5]]
    sets = [al.shingles(al.normalize_text(d), 3) for d in docs]
    split_of = ["train" if (i % 2) ^ (i >= 40) else "test" for i in range(len(docs))]
    pairs, _ = al.find_near_duplicates(sets, split_of, 0.6)
    got = {(i, j) for i, j, _ in pairs}
    want = {(i, j) for i in range(len(docs)) for j in range(i + 1, len(docs))
            if split_of[i] != split_of[j] and al.jaccard(sets[i], sets[j]) >= 0.6}
    assert got == want and want


def test_incomplete_blocks_are_not_pass():
    df = pd.DataFrame({"text": [BASE * 2 + f"u{i}" for i in range(6)], "label": [0, 1] * 3})
    rep = al.audit(df, "relevance", splits=_manual(df, [0, 1]), max_block=2)
    assert rep["checks"]["near_duplicates"]["status"] in ("NOT_RUN", "FAIL")


def test_conflicting_label_sentence_and_group_leak_evidence():
    rows = []
    for a in range(20):
        for s in range(3):
            rows.append({"article_id": f"a{a}", "sentence": _unique_text(a * 10 + s),
                         "label": int(s == 0), "target": f"t{a}"})
    df = pd.DataFrame(rows)
    # conflicting label: same sentence+target, different labels, in train and test
    df.loc[0, "sentence"] = "dup sentence about the fire"
    df.loc[0, "target"] = "same"
    df.loc[40, "sentence"] = "Dup sentence about the fire."
    df.loc[40, "target"] = "same"
    df.loc[40, "label"] = 1 - df.loc[0, "label"]
    rep = al.audit(df, "evidence", target_col="target", synthetic=True)
    assert rep["checks"]["duplicate_text_label_conflicts"]["counts"]["text_and_target"][
        "conflicting_label_groups"] >= 0  # smoke: computed
    forced = {"train": np.arange(0, 30), "test": np.arange(30, 60)}
    rep = al.audit(df, "evidence", splits=forced, target_col="target")
    c = rep["checks"]["duplicate_text_label_conflicts"]
    assert c["status"] == "FAIL" and c["counts"]["text_and_target"]["conflicting_across_splits"] == 1
    # group leak: article a5 rows 15..17 split across train/test
    forced = {"train": np.arange(0, 16), "test": np.arange(16, 60)}
    rep = al.audit(df, "evidence", splits=forced)
    c = rep["checks"]["id_overlap"]
    assert c["status"] == "FAIL" and c["counts"]["ids_across_splits"] == 1
    assert c["examples"][0]["id"] == "a5"


def test_evidence_group_split_has_no_id_overlap_but_flags_structural_risk():
    rows = [{"article_id": f"a{a}", "sentence": _unique_text(a * 5 + s), "label": s % 2}
            for a in range(30) for s in range(4)]
    rep = al.audit(pd.DataFrame(rows), "evidence")
    assert rep["checks"]["id_overlap"]["status"] == "PASS"
    assert rep["checks"]["split_granularity"]["status"] == "STRUCTURAL_RISK"
    assert rep["overall"]["leakage_free_claim"] is False


def test_syndicated_article_across_groups_detected_for_evidence():
    sents = [f"{BASE}number {k} unique clause {k * 7}" for k in range(8)]
    rows = []
    for a in range(30):
        for s in range(4):
            rows.append({"article_id": f"a{a}", "sentence": _unique_text(a * 5 + s), "label": s % 2})
    df = pd.DataFrame(rows)
    for k, aid in ((0, "a0"), (1, "a29")):                        # a0 and a29 become copies
        idx = df.index[df.article_id == aid]
        for n, i in enumerate(idx):
            df.loc[i, "sentence"] = sents[n] + " syndicated wire copy words here to pad length"
    splits = {"train": np.where(df.article_id != "a29")[0], "test": np.where(df.article_id == "a29")[0]}
    c = al.audit(df, "evidence", splits=splits)["checks"]["near_duplicates"]
    assert c["status"] == "FAIL" and c["counts"]["unit"].startswith("article")


def test_row_level_splits_flagged_and_threshold_tuning_structural():
    df = _relevance_df()
    rep = al.audit(df, "relevance")
    assert rep["checks"]["split_granularity"]["status"] == "STRUCTURAL_RISK"
    t = rep["checks"]["threshold_tuning_on_reported_rows"]
    assert t["status"] == "STRUCTURAL_RISK" and t["counts"]["same_rows"] is True
    assert any("calibrate_thresholds.py" in r for r in t["refs"])
    assert rep["splits"]["test"]["rows"] == 12   # 20% of 60, replicates repo split


def test_not_run_is_explicit_and_no_clean_claim():
    rep = al.audit(_relevance_df(), "relevance")
    for k in ("cluster_overlap", "source_overlap", "id_overlap"):
        assert rep["checks"][k]["status"] == "NOT_RUN" and rep["checks"][k]["reason"]
    assert rep["overall"]["leakage_free_claim"] is False
    assert "cluster_overlap" in rep["overall"]["not_run"]


def test_cluster_and_source_checks():
    df = _relevance_df()
    df["cluster"] = [f"c{i // 2}" for i in range(len(df))]      # pairs (2k, 2k+1)
    df["source"] = ["s_a"] * 30 + ["s_b"] * 30
    sp = {"train": np.arange(0, 41), "test": np.arange(41, 60)}  # splits pair (40,41)
    rep = al.audit(df, "relevance", splits=sp, cluster_col="cluster", source_col="source")
    assert rep["checks"]["cluster_overlap"]["status"] == "FAIL"
    assert rep["checks"]["cluster_overlap"]["counts"]["clusters_across_splits"] == 1
    assert rep["checks"]["source_overlap"]["status"] == "STRUCTURAL_RISK"
    sp2 = {"train": np.arange(0, 30), "test": np.arange(30, 60)}
    rep2 = al.audit(df, "relevance", splits=sp2, source_col="source")
    assert rep2["checks"]["source_overlap"]["status"] == "PASS"


def test_prompt_overlap_detects_prompt_text(tmp_path):
    (tmp_path / "p.py").write_text('SYSTEM = """You are a strict JSON news event classifier for Bangladesh."""\n')
    df = _relevance_df()
    df.loc[55, "text"] = "xx You are a strict JSON news event classifier for Bangladesh. yy"
    rep = al.audit(df, "relevance", splits=_manual(df, [55, 56]), prompt_dir=tmp_path)
    c = rep["checks"]["prompt_example_overlap"]
    assert c["status"] == "FAIL" and c["counts"]["eval_rows_containing_prompt_text"] == 1
    ok = al.audit(_relevance_df(), "relevance", prompt_dir=tmp_path)["checks"]["prompt_example_overlap"]
    assert ok["status"] == "PASS"


def test_real_repo_prompts_scan_runs():
    from pathlib import Path
    pd_ = Path(__file__).resolve().parents[1] / "newsintel_staging" / "llm" / "prompts"
    rep = al.audit(_relevance_df(), "relevance", prompt_dir=pd_)
    assert rep["checks"]["prompt_example_overlap"]["counts"]["snippets_scanned"] > 0


def test_event_type_scheme_and_manifest(tmp_path):
    n = 100
    df = pd.DataFrame({"article_id": [f"x{i}" for i in range(n)],
                       "text": [_unique_text(i) for i in range(n)],
                       "has_accident": [i % 2 for i in range(n)],
                       "has_disaster": [(i // 2) % 2 for i in range(n)],
                       "has_crime": [(i // 4) % 2 for i in range(n)]})
    sp = al.reconstruct_splits("event_type", df)
    assert len(sp["test"]) == 20 and set(sp["train"]).isdisjoint(sp["test"])
    sp3 = al.reconstruct_splits("event_type", df, "training_lineage")
    assert set(sp3) == {"train", "valid", "test"} and len(sp3["valid"]) == len(sp3["test"]) == 10
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"train": list(range(80)), "test": list(range(80, 100))}))
    loaded = al.load_split_manifest(m, df)
    rep = al.audit(df, "event_type", splits=loaded)
    assert rep["scheme"] == "manifest" and rep["checks"]["id_overlap"]["status"] == "PASS"
    csvm = tmp_path / "m.csv"
    pd.DataFrame({"article_id": df.article_id, "split": ["train"] * 80 + ["test"] * 20}).to_csv(csvm, index=False)
    assert len(al.load_split_manifest(csvm, df, "article_id")["test"]) == 20
    with pytest.raises(ValueError):
        al.reconstruct_splits("evidence", df, "training_lineage")


def test_cli_roundtrip(tmp_path):
    df = _relevance_df()
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    out = tmp_path / "r.json"
    rc = al.main(["--task", "relevance", "--data", str(p), "--out", str(out), "--prompt-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads(out.read_text())
    assert rep["schema_version"] == 1 and rep["input"]["sha256"]
