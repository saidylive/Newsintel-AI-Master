"""Gold-300 sampling: determinism, disjointness, dedup, grouping, shortfalls (SYNTHETIC data)."""
from __future__ import annotations

import json
import random
from collections import Counter

from ml.evaluation.gold300 import sampling
from ml.evaluation.gold300.common import sha256_file, write_jsonl
from tests.gold300_synth import synth_body, synth_pool


def _run(tmp_path, pools, seed=7, quotas=None, **kw):
    a, r = tmp_path / "acc.jsonl", tmp_path / "rej.jsonl"
    write_jsonl(a, pools["rule_accepted"])
    write_jsonl(r, pools["rule_rejected"])
    rows, man = sampling.sample([str(a)], [str(r)], sampling.SampleParams(seed=seed, **kw), quotas)
    return rows, man, a


def test_default_quotas_and_disjoint(tmp_path):
    rows, man, _ = _run(tmp_path, synth_pool())
    assert man["n_selected"] == {"pilot": 50, "test": 250}
    assert not man["shortfalls"]
    pilot = {r["article_id"] for r in rows if r["split"] == "pilot"}
    test = {r["article_id"] for r in rows if r["split"] == "test"}
    assert not pilot & test
    gp = {r["group_id"] for r in rows if r["split"] == "pilot"}
    gt = {r["group_id"] for r in rows if r["split"] == "test"}
    assert not gp & gt
    cells = Counter((r["split"], r["stratum"], r["pool"]) for r in rows)
    assert set(cells.values()) == {5, 25}


def test_deterministic_given_seed_and_input(tmp_path):
    pools = synth_pool()
    r1, m1, a = _run(tmp_path, pools, seed=3)
    r2, m2, _ = _run(tmp_path, pools, seed=3)
    r3, m3, _ = _run(tmp_path, pools, seed=4)
    assert [r["article_id"] for r in r1] == [r["article_id"] for r in r2]
    assert m1["selection_id_sha256"] == m2["selection_id_sha256"]
    assert m1["selection_id_sha256"] != m3["selection_id_sha256"]
    assert m1["inputs"][0]["sha256"] == sha256_file(a)
    assert m1["params"]["seed"] == 3 and "pandas" in m1["versions"]
    json.dumps(m1)  # serialisable


def test_exact_and_near_dup_removed(tmp_path):
    pools = synth_pool(n_per_cell=8)
    base = pools["rule_accepted"][0]
    exact = dict(base, article_id="syn-exact", body="  " + base["body"].upper() + "\n")
    words = base["body"].split()
    words[30] = "changedword"  # 1 of ~60 words -> Jaccard ~0.95
    near = dict(base, article_id="syn-near", body=" ".join(words))
    pools["rule_accepted"] += [exact, near]
    q = {"pilot": {"accident": {"rule_accepted": 8}}, "test": {}}
    rows, man, _ = _run(tmp_path, pools, quotas=q)
    ids = {r["article_id"] for r in rows}
    assert "syn-exact" not in ids and "syn-near" not in ids
    assert man["report"]["exact_dup_dropped"] >= 1 and man["report"]["near_dup_dropped"] >= 1


def test_same_incident_never_straddles(tmp_path):
    pools = synth_pool(n_per_cell=30)
    for pool in pools.values():  # upstream cluster ids: 3 articles per incident
        for i, r in enumerate(pool):
            r["incident_id"] = f"inc-{r['candidate_stratum']}-{i // 3}"
    q = {"pilot": {"accident": {"rule_accepted": 5}}, "test": {"accident": {"rule_accepted": 5}}}
    rows, _, _ = _run(tmp_path, pools, quotas=q)
    by_group = {}
    for r in rows:
        assert by_group.setdefault(r["group_id"], r["split"]) == r["split"]
    assert len({r["group_id"] for r in rows}) == len(rows)  # one article per group


def test_shingle_groups_without_cluster_ids(tmp_path):
    rng = random.Random(5)
    base = synth_body(rng, "en", 80)
    w = base.split()
    sib = " ".join(w[:50] + [f"z{i}q" for i in range(30)])  # shares ~half -> grouped, not dup
    pools = {"rule_accepted": [
        {"article_id": "a1", "body": base, "candidate_stratum": "crime", "language": "en"},
        {"article_id": "a2", "body": sib, "candidate_stratum": "crime", "language": "en"}],
        "rule_rejected": []}
    q = {"pilot": {"crime": {"rule_accepted": 1}}, "test": {"crime": {"rule_accepted": 1}}}
    rows, man, _ = _run(tmp_path, pools, quotas=q)
    assert man["report"]["n_groups"] == 1 and man["report"]["near_dup_dropped"] == 0
    assert len(rows) == 1  # second one cannot go to the other split
    assert man["shortfalls"] and man["shortfalls"][0]["shortfall"] == 1


def test_shortfall_reported_not_filled(tmp_path):
    pools = synth_pool(n_per_cell=60)
    pools["rule_rejected"] = [r for r in pools["rule_rejected"]
                              if r["candidate_stratum"] != "crop_report"][:]
    pools["rule_rejected"] += [r for r in synth_pool(3, seed=9)["rule_rejected"]
                               if r["candidate_stratum"] == "crop_report"]
    rows, man, _ = _run(tmp_path, pools)
    sf = [s for s in man["shortfalls"] if s["stratum"] == "crop_report" and s["pool"] == "rule_rejected"]
    assert sum(s["shortfall"] for s in sf) == 30 - 3
    got = sum(1 for r in rows if r["stratum"] == "crop_report" and r["pool"] == "rule_rejected")
    assert got == 3
    assert man["n_selected"]["test"] < 250
