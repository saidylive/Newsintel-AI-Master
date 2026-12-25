"""Gold-300 v0.3 pilot preparation: pools, training-overlap exclusion, language quota, blinding,
determinism, shortfalls and an end-to-end CLI pass. ALL DATA HERE IS SYNTHETIC (generated in tmp)."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from ml.evaluation.gold300 import build_pools, export, sampling, sampling_v03
from ml.evaluation.gold300.__main__ import main as cli
from ml.evaluation.gold300.common import POOLS, STRATA, read_records, write_jsonl
from tests.gold300_synth import synth_body, synth_pool

TYPES = ("accident", "disaster", "crime", "crop_report")
SENT = "synthetic unique silver training sentence about a river boat capsize"
SEED = 20260101
Q = {"pilot": {s: {p: 2 for p in POOLS} for s in STRATA},
     "test": {s: {p: 4 for p in POOLS} for s in STRATA}}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _title(aid: str) -> str:
    return "headline " + _sha(aid)[:8]  # synthetic headline; carries no id


def _build_corpus(root: Path) -> dict:
    rng = random.Random(5)
    rows, pf = [], []
    info: dict = {"train": [], "suffix_dup": None, "near_dup": None, "sent_overlap": None, "dup_id": None}

    def add(aid, lang, kept, kw=(), eh=(), top="disaster", score=0.3, body=None, title=None):
        body = body if body is not None else synth_body(rng, lang, 60)
        rows.append({"article_id": aid, "title": title or _title(aid), "body": body, "url": f"http://x/{aid}",
                     "source": "bdnews24" if lang == "bn" else "thedailystar",
                     "published_at": pd.Timestamp("2015-05-01", tz="UTC"), "language": lang,
                     "body_hash": _sha(body), "word_count": len(body.split())})
        pf.append({"article_id": aid, "kept": kept, "keyword_hits": list(kw), "embedding_hits": list(eh),
                   "embedding_top_type": top, "embedding_top_score": score, "heuristic_kept": True,
                   "drop_reason": "" if kept else "no_signal_fired"})
        return body

    for t in TYPES:  # accepted pool: bn plentiful; English only for crime (3) -> shortfall elsewhere
        for i in range(60):
            add(f"bdnews24__acc_{t}_bn{i:03d}", "bn", True, [t], top=t, score=0.8)
        for i in range(3 if t == "crime" else 0):
            add(f"thedailystar__acc_{t}_en{i:03d}", "en", True, [t], top=t, score=0.8)
    for t in TYPES:  # rejected near-miss
        for i in range(40):
            add(f"prothomalo__rej_{t}_bn{i:03d}", "bn", False, top=t, score=0.66)
        for i in range(12 if t in ("accident", "crime") else 0):
            add(f"thedailystar__rej_{t}_en{i:03d}", "en", False, top=t, score=0.55)
    for i in range(80):
        add(f"prothomalo__rej_non_bn{i:03d}", "bn", False, top="disaster", score=0.3)
    for i in range(40):
        add(f"thedailystar__rej_non_en{i:03d}", "en", False, top="disaster", score=0.2)

    train_ids = [f"bdnews24__acc_{t}_bn{i:03d}" for t in TYPES for i in (57, 58, 59)]
    info["train"] = train_ids
    bodies = {r["article_id"]: r["body"] for r in rows}
    # cross-prefix duplicate of a training id, otherwise unrelated text
    info["suffix_dup"] = "kaggle__acc_crime_bn059"
    add(info["suffix_dup"], "bn", False, top="crime", score=0.66)
    # near-duplicate (one word changed) of a training article
    w = bodies[train_ids[0]].split(" ")
    w[10] = "ভিন্নশব্দ"
    info["near_dup"] = "prothomalo__rej_accident_nd000"
    add(info["near_dup"], "bn", False, top="accident", score=0.66, body=" ".join(w),
        title=_title(train_ids[0]))
    # sentence that also sits in an id-less silver NER row
    info["sent_overlap"] = "prothomalo__rej_accident_so000"
    add(info["sent_overlap"], "bn", False, top="accident", score=0.66,
        body=synth_body(rng, "bn", 55) + " " + SENT + ". " + synth_body(rng, "bn", 5))
    # duplicated article id in the corpus
    info["dup_id"] = "prothomalo__dup_id"
    add(info["dup_id"], "bn", False, top="crime", score=0.66)
    add(info["dup_id"], "bn", False, top="crime", score=0.66)

    st = root / "data" / "staging"
    st.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(st / "02_cleaned_articles.parquet")
    pd.DataFrame(pf).to_parquet(st / "02b_prefilter_decisions.parquet")
    pd.DataFrame({"article_id": train_ids}).to_parquet(st / "03_pass1_results.parquet")
    gp = root / "data" / "generic" / "processed"
    gp.mkdir(parents=True)
    write_jsonl(gp / "ner_train.jsonl", [{"tokens": SENT.split() + ["."], "tags": ["O"] * (len(SENT.split()) + 1),
                                           "lang": "en", "source": "newsintel_silver"}])
    info["bodies"] = {r["article_id"]: r["body"] for r in rows}
    return info


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("g300v03")
    root, priv = base / "intake", base / "private"
    info = _build_corpus(root)
    excl = base / "repo" / "gold300_exclusions.json"
    pm = build_pools.build(root, priv / "pools", excl, SEED, oversample_bn=60, oversample_en=30)
    man_out = base / "repo" / "gold300_selection_manifest.json"
    q_path = base / "quotas.json"
    q_path.write_text(json.dumps(Q))
    man = sampling_v03.run(str(priv / "pools"), str(priv), str(man_out), str(excl), SEED, 0.3, str(q_path))
    return {"base": base, "root": root, "priv": priv, "info": info, "excl": excl, "pm": pm,
            "man": man, "man_out": man_out, "q_path": q_path}


def _pool_ids(priv) -> set[str]:
    ids = set()
    for p in POOLS:
        ids |= set(pd.read_parquet(priv / "pools" / f"pool_{p}.parquet").article_id)
    return ids


# ------------------------------------------------------------------ exclusion
def test_training_overlap_excluded_from_pools(world):
    ids, info = _pool_ids(world["priv"]), world["info"]
    assert not ids & set(info["train"])                     # (a) ids in teacher/training tables
    assert info["suffix_dup"] not in ids                    # (b) cross-prefix duplicate (id suffix)
    assert info["near_dup"] not in ids                      # (c) 5-word-shingle near-duplicate
    assert info["sent_overlap"] not in ids                  # id-less NER silver sentence overlap
    assert info["dup_id"] not in ids                        # ambiguous duplicated id
    wf = world["pm"]["waterfall"]
    assert wf["article_id_duplicated_in_corpus_removed"] == 2
    assert wf["article_id_in_training_tables"] == len(info["train"])
    assert wf["id_suffix_shared_with_training"] == 1
    rem = world["pm"]["candidate_removals"]
    assert rem["near_duplicate_5w_jaccard_ge_0.8_of_training_article"] == 1
    assert rem["sentence_overlap_with_id_less_silver_training_rows"] == 1


def test_exclusion_file_has_hashes_not_text(world):
    txt = world["excl"].read_text(encoding="utf-8")
    ex = json.loads(txt)
    salt = (world["priv"] / "pools" / "release_salt_PRIVATE.txt").read_text().strip()
    for aid in world["info"]["train"]:
        assert build_pools.salted(salt, aid) in ex["excluded_article_id_hashes"]
        assert aid not in txt
    assert ex["notes"]["cannot_be_checked"] and ex["notes"]["checked_on_candidates_only"]
    for body in list(world["info"]["bodies"].values())[:20]:
        assert body[:25] not in txt
    assert world["man"]["selected_hashes_found_in_exclusion_list"] == 0


def test_stratum_rules():
    assert build_pools.accepted_stratum(["crime"], [], "disaster", "a", 1) == ("crime", "keyword_single")
    assert build_pools.accepted_stratum(["crime", "accident"], [], "accident", "a", 1)[0] == "accident"
    assert build_pools.accepted_stratum([], ["crop_report"], None, "a", 1) == ("crop_report", "embedding_single")
    assert build_pools.accepted_stratum([], [], "crime", "a", 1) == ("non_target", "no_type_signal")
    assert build_pools.rejected_stratum("crime", 0.66, "bn")[0] == "crime"
    assert build_pools.rejected_stratum("crime", 0.55, "bn")[0] == "non_target"
    assert build_pools.rejected_stratum("crime", 0.55, "en")[0] == "crime"


# ------------------------------------------------------------------ selection
def test_pilot_test_disjoint_by_article_and_group(world):
    rows = read_records(world["priv"] / "selection_PRIVATE.jsonl")
    pil = [r for r in rows if r["split"] == "pilot"]
    tst = [r for r in rows if r["split"] == "test"]
    assert not {r["article_id"] for r in pil} & {r["article_id"] for r in tst}
    assert not {r["group_id"] for r in pil} & {r["group_id"] for r in tst}
    assert len({r["group_id"] for r in rows}) == len(rows)  # <= 1 article per group overall
    assert not {r["article_id"] for r in rows} & set(world["info"]["train"])


def test_language_quota_and_shortfall_reporting(world):
    man = world["man"]
    cells = man["per_cell"]
    # English available in rejected accident/crime -> >= ceil(0.3*q) satisfied
    assert cells["test|crime|rule_rejected"]["en"] >= 2 and cells["pilot|crime|rule_rejected"]["en"] >= 1
    assert cells["test|accident|rule_rejected"]["en"] >= 2
    # no English in accepted accident -> cell still filled with bn, English shortfall reported
    assert cells["test|accident|rule_accepted"]["selected"] == 4 and cells["test|accident|rule_accepted"]["en"] == 0
    ls = {(s["split"], s["stratum"], s["pool"]): s for s in man["language_shortfalls"]}
    s = ls[("test", "accident", "rule_accepted")]
    assert s["en_shortfall"] == 2 and s["en_candidates_available"] == 0 and s["filled_with_bn"] == 4
    # accepted non_target does not exist by construction -> cell shortfall, never refilled
    sf = {(s["split"], s["stratum"], s["pool"]): s for s in man["shortfalls"]}
    assert sf[("test", "non_target", "rule_accepted")]["selected"] == 0
    assert sf[("test", "non_target", "rule_accepted")]["shortfall"] == 4
    assert ("test", "crime", "rule_rejected") not in sf
    assert man["language_shares"]["all"]["en"] > 0


def test_inclusion_probabilities_recorded(world):
    inc = world["man"]["inclusion"]["rule_rejected|crime|en"]
    pop = world["pm"]["population_eligible"]["rule_rejected|crime|en"]
    assert inc["population_eligible"] == pop == 12
    assert inc["pi_test_approx"] == pytest.approx(inc["n_test"] / (pop - inc["n_pilot"]))
    assert inc["weight_test"] == pytest.approx(1 / inc["pi_test_approx"])
    for a in world["man"]["selected_articles"]:
        assert a["pi_approx"] and 0 < a["pi_approx"] <= 1
        assert len(a["hid"]) == 16


def test_manifest_has_no_text_or_private_ids(world):
    txt = world["man_out"].read_text(encoding="utf-8")
    for r in read_records(world["priv"] / "selection_PRIVATE.jsonl"):
        assert r["article_id"] not in txt and r["body"][:25] not in txt and r["group_id"] not in txt


def test_deterministic_rerun(world, tmp_path):
    rows1 = read_records(world["priv"] / "selection_PRIVATE.jsonl")
    pools = world["priv"] / "pools"
    r2, m2 = sampling_v03.sample_v03([str(pools / "pool_rule_accepted.parquet")],
                                     [str(pools / "pool_rule_rejected.parquet")],
                                     sampling.SampleParams(seed=SEED), Q, 0.3, world["pm"],
                                     (pools / "release_salt_PRIVATE.txt").read_text().strip())
    assert [(r["split"], r["article_id"]) for r in rows1] == [(r["split"], r["article_id"]) for r in r2]
    assert m2["selection_id_sha256"] == world["man"]["selection_id_sha256"]
    r3, _ = sampling_v03.sample_v03([str(pools / "pool_rule_accepted.parquet")],
                                    [str(pools / "pool_rule_rejected.parquet")],
                                    sampling.SampleParams(seed=SEED + 1), Q, 0.3, world["pm"])
    assert {r["article_id"] for r in r3} != {r["article_id"] for r in rows1}
    # pool build itself is deterministic
    pm2 = build_pools.build(world["root"], tmp_path / "pools2", None, SEED, oversample_bn=60, oversample_en=30)
    assert pm2["pool_files_sha256"] != {} and pm2["candidates_after_overlap_checks"] == \
        world["pm"]["candidates_after_overlap_checks"]


def test_equals_v01_sampler_without_language_quota(tmp_path):
    pools = synth_pool(n_per_cell=40)
    a, r = tmp_path / "a.jsonl", tmp_path / "r.jsonl"
    write_jsonl(a, pools["rule_accepted"])
    write_jsonl(r, pools["rule_rejected"])
    p = sampling.SampleParams(seed=11)
    old, _ = sampling.sample([str(a)], [str(r)], p, Q)
    new, _ = sampling_v03.sample_v03([str(a)], [str(r)], p, Q, min_en_share=0.0)
    assert [(x["split"], x["article_id"], x["group_id"]) for x in old] == \
           [(x["split"], x["article_id"], x["group_id"]) for x in new]


# ------------------------------------------------------------------ blinding
def test_private_export_is_blinded(world):
    priv, base = world["priv"], world["base"]
    sel = read_records(priv / "selection_PRIVATE.jsonl")
    hids = [a["hid"] for a in world["man"]["selected_articles"]]
    blob = ""
    files = 0
    for split in ("pilot", "test"):
        d = priv / f"annotator_{split}"
        for f in d.iterdir():
            blob += f.read_text(encoding="utf-8")
            files += 1
        for r in read_records(d / f"annotator_{split}.jsonl"):
            assert set(r) <= set(export.ANNOTATOR_EXPORT_KEYS) and r["article_id"].startswith("g300-")
        assert not (priv / "keys").resolve() in d.resolve().parents
    assert files >= 10
    for r in sel:
        assert r["article_id"] not in blob and r["group_id"] not in blob
        assert r["article_id"].split("__")[-1] not in blob
    for h in hids:
        assert h not in blob
    for forbidden in ("stratum", "rule_accepted", "rule_rejected", "silver", "candidate_stratum", "grp-",
                      "stratum_rule", "keyword_hits", "embedding_top", "near_miss", "low_score", "pool_"):
        assert forbidden not in blob
    key = json.loads((priv / "keys" / "key_test_PRIVATE.json").read_text(encoding="utf-8"))
    assert "stratum" in next(iter(key["articles"].values()))   # lives only in the private key


# ------------------------------------------------------------------ end-to-end CLI on synthetic annotations
def test_cli_validate_agreement_adjudicate_evaluate_synthetic(world, tmp_path, capsys):
    priv = world["priv"]
    exp = priv / "annotator_pilot" / "annotator_pilot.jsonl"
    arts = read_records(exp)

    def ann(a, who, types):
        body = a["body"]
        end = body.index("।") + 1 if "।" in body else body.index(".") + 1
        spans = [{"start": 0, "end": end, "text": body[:end], "event_type": types[0]}] if types else []
        return {"article_id": a["article_id"], "annotator_id": who, "event_present": bool(types),
                "event_types": types, "location": None, "event_date": None,
                "counts": {"death_count": None, "injury_count": None, "affected_count": None},
                "evidence_spans": spans, "entities": [], "relations": [], "notes": "SYNTHETIC TEST"}

    A = [ann(a, "a01", ["crime"]) for a in arts]
    B = [ann(a, "a02", ["crime"] if i % 5 else ["accident"]) for i, a in enumerate(arts)]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(pa, A)
    write_jsonl(pb, B)
    assert cli(["validate", "--annotations", str(pa), "--export", str(exp),
                "--report", str(tmp_path / "v.json")]) == 0
    assert cli(["agreement", "--a", str(pa), "--b", str(pb), "--bootstrap", "20",
                "--report", str(tmp_path / "ag.json")]) == 0
    assert json.loads((tmp_path / "ag.json").read_text())
    q = tmp_path / "queue.jsonl"
    assert cli(["adjudicate", "queue", "--a", str(pa), "--b", str(pb), "--export", str(exp),
                "--out", str(q)]) == 0
    queue = read_records(q)
    assert 0 < len(queue) < len(arts)
    dec = []
    for item in queue:
        d = dict(item["annotation_a"])
        d["adjudicator_id"], d["annotator_id"] = "a03", None
        dec.append(d)
    dpath, gold = tmp_path / "dec.jsonl", tmp_path / "gold.jsonl"
    write_jsonl(dpath, dec)
    assert cli(["adjudicate", "merge", "--a", str(pa), "--b", str(pb), "--export", str(exp),
                "--decisions", str(dpath), "--out", str(gold)]) == 0
    g = read_records(gold)
    assert len(g) == len(arts) and all(x["label_provenance"] == "human_gold" for x in g)
    preds = [{"article_id": a["article_id"], "event_types": ["crime"]} for a in arts]
    pp = tmp_path / "pred.jsonl"
    write_jsonl(pp, preds)
    assert cli(["evaluate", "--gold", str(gold), "--predictions", str(pp),
                "--key", str(priv / "keys" / "key_pilot_PRIVATE.json"), "--bootstrap", "20",
                "--report", str(tmp_path / "ev.json")]) == 0
    rep = json.loads((tmp_path / "ev.json").read_text())
    assert rep["n_gold"] == len(arts)
    # silver / non-human gold is refused by evaluate
    silver = tmp_path / "silver.jsonl"
    write_jsonl(silver, [{**x, "label_provenance": "silver"} for x in g])
    with pytest.raises(SystemExit):
        cli(["evaluate", "--gold", str(silver), "--predictions", str(pp)])
