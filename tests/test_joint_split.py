"""Synthetic tests for the joint article split, the cross-task contamination detector and the hold-outs.

Code behaviour only (synthetic Bengali/English rows) -- these are not evidence about the real corpus.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data_splits.split_joint import (ENGLISH_SOURCES, build_joint_articles, build_joint_evidence, holdout_masks,
                                        holdout_split)
from ml.evaluation.audit_joint import cross_task_contamination
from ml.evaluation.holdout_baselines import macro_f1_stat

COMBOS = ["no_event", "accident", "crime", "disaster"]
SOURCES = ["bdnews24", "bdpratidin", "thedailystar", "newagebd"]


def _frame(n=300):
    rows = []
    for i in range(n):
        src = SOURCES[i % 4]
        year = 2010 + (i % 12)                       # 2010..2021
        rows.append({
            "article_id": f"{['bdnews24', 'bdpratidin', 'thedailystar', 'newagebd'][i % 4]}__h{i}",
            "text": f"সংবাদ {i} " + " ".join(f"শব্দ{i}x{j}" for j in range(60)),
            "language": "bn" if src in ("bdnews24", "bdpratidin") else "en", "source": src,
            "combo": COMBOS[i % 4], "relevant": int(i % 4 != 0),
            "has_accident": int(i % 4 == 1), "has_disaster": int(i % 4 == 3), "has_crime": int(i % 4 == 2),
            "has_crop_report": 0, "suffix": f"h{i}", "prefix": "x", "incidents": [],
            "published_at": pd.Timestamp(f"{year}-03-05", tz="UTC")})
    fr = pd.DataFrame(rows)
    # planted structure
    fr.loc[11, "text"] = fr.loc[10, "text"]                                        # exact duplicate
    fr.loc[21, "text"] = fr.loc[20, "text"].replace("শব্দ20x3 ", "বদল ")             # near duplicate
    fr.loc[31, ["article_id", "suffix"]] = ["kaggle__h30", "h30"]                  # cross-prefix suffix twin of 30
    fr.at[41, "incidents"] = ["accident|x|gid_1|2020-01-01"]
    fr.at[40, "incidents"] = ["accident|x|gid_1|2020-01-01"]                       # same incident
    return fr


def _evidence(fr, n_news=200, n_public=40):
    rows = []
    for i in range(n_news):
        for k in range(3):
            sent = f"document {i} sentence {k} " + " ".join(f"u{i}_{k}_{j}" for j in range(8))
            rows.append({"document_id": fr["article_id"].iat[i], "target_type": "EVENT", "target": "flood",
                         "target_description": "x", "event_type": "disaster", "sentence": sent, "sentence_index": k,
                         "label": k % 2, "language": fr["language"].iat[i], "source": "newsintel"})
    # a syndicated sentence shared by two otherwise unrelated news documents (articles 60 and 61)
    shared = "this long syndicated boilerplate sentence appears in two different articles of the corpus"
    for i in (60, 61):
        rows.append({"document_id": fr["article_id"].iat[i], "target_type": "EVENT", "target": "flood",
                     "target_description": "x", "event_type": "disaster", "sentence": shared, "sentence_index": 9,
                     "label": 0, "language": "en", "source": "newsintel"})
    for d in range(n_public):
        for k in range(3):
            sent = f"public doc {d} sentence {k} " + " ".join(f"p{d}_{k}_{j}" for j in range(8))
            rows.append({"document_id": f"fever{d}", "target_type": "CLAIM", "target": "claim", "target_description": "x",
                         "event_type": "none", "sentence": sent, "sentence_index": k, "label": k % 2, "language": "en",
                         "source": "fever"})
    # public boilerplate shared by public docs 0 and 1
    for d in (0, 1):
        rows.append({"document_id": f"fever{d}", "target_type": "CLAIM", "target": "claim", "target_description": "x",
                     "event_type": "none", "sentence": "shared public boilerplate sentence used by two fever documents ok",
                     "sentence_index": 7, "label": 0, "language": "en", "source": "fever"})
    return pd.DataFrame(rows)


def _build(seed=13, fr=None, ev=None):
    fr = _frame() if fr is None else fr
    ev = _evidence(fr) if ev is None else ev
    res_a, gr = build_joint_articles(fr, ev, seed)
    art_part = {i: k for k, s in enumerate(("train", "valid", "test")) for i in res_a.partitions[s]}
    res_e = build_joint_evidence(ev, art_part, seed)
    return fr, ev, res_a, gr, art_part, res_e


def test_planted_article_in_all_three_tasks_lands_in_one_partition():
    fr, ev, res_a, gr, art_part, res_e = _build()
    ev_part = {}
    for p, idx in res_e.partitions.items():
        for i in idx:
            ev_part.setdefault(ev["document_id"].iat[i], set()).add(p)
    # every kept evidence document sits in exactly one partition, and it is the article's partition
    names = ("train", "valid", "test")
    for doc, ps in ev_part.items():
        if doc in art_part:
            assert ps == {names[art_part[doc]]}, doc
    # the relevance and event-type tasks derive from the same article partition
    ids = {i for v in res_a.partitions.values() for i in v}
    assert ids == set(fr["article_id"]) and sum(len(v) for v in res_a.partitions.values()) == len(fr)


def test_exact_near_suffix_incident_and_shared_evidence_sentence_groups_stay_together():
    fr, ev, res_a, gr, art_part, res_e = _build()
    ids = fr["article_id"].tolist()
    p = lambda i: art_part[ids[i]]
    assert p(10) == p(11)           # exact duplicate
    assert p(20) == p(21)           # near duplicate
    assert p(30) == p(31)           # same suffix, other prefix
    assert p(40) == p(41)           # same incident key
    assert p(60) == p(61)           # share a long evidence sentence
    g = gr.group_of
    assert g[10] == g[11] and g[20] == g[21] and g[30] == g[31] and g[40] == g[41] and g[60] == g[61]
    assert res_a.stats["groups_per_partition"]["groups_in_more_than_one_partition"] == 0


def test_public_groups_not_split_and_filter_leaves_no_cross_partition_sentence():
    fr, ev, res_a, gr, art_part, res_e = _build()
    part_of_row = {i: p for p, idx in res_e.partitions.items() for i in idx}
    d0 = ev.index[ev["document_id"] == "fever0"]
    d1 = ev.index[ev["document_id"] == "fever1"]
    assert {part_of_row.get(i) for i in list(d0) + list(d1)} - {None} <= {"train", "valid", "test"}
    assert len({part_of_row[i] for i in list(d0) + list(d1) if i in part_of_row}) == 1     # linked docs: one partition
    seen: dict = {}
    for p, idx in res_e.partitions.items():
        for s in ev["sentence"].iloc[idx]:
            seen.setdefault(s, set()).add(p)
    assert all(len(v) == 1 for v in seen.values())


def test_deterministic_and_seed_sensitive():
    _, _, a1, g1, _, e1 = _build(13)
    _, _, a2, g2, _, e2 = _build(13)
    assert a1.partitions == a2.partitions and e1.partitions == e2.partitions
    assert np.array_equal(g1.group_of, g2.group_of)
    _, _, a3, *_ = _build(5)
    assert a3.partitions != a1.partitions


def test_contamination_detector_zero_for_joint_and_fires_on_contaminated_fixture():
    fr, ev, res_a, gr, art_part, res_e = _build()
    names = ("train", "valid", "test")
    ids = {"relevance": {p: set(res_a.partitions[p]) for p in names},
           "event_type": {p: set(res_a.partitions[p]) for p in names}}
    ids["evidence"] = {p: set(ev["document_id"].iloc[idx][ev["source"].iloc[idx] == "newsintel"]) for p, idx in res_e.partitions.items()}
    assert cross_task_contamination(ids)["contaminated_articles"] == 0
    # deliberately move one test article's evidence into evidence-train
    victim = sorted(res_a.partitions["test"])[0]
    bad = {t: {p: set(s) for p, s in parts.items()} for t, parts in ids.items()}
    for p in names:
        bad["evidence"][p].discard(victim)
    bad["evidence"]["train"].add(victim)
    r = cross_task_contamination(bad)
    assert r["contaminated_articles"] >= 1
    assert r["pairwise"]["relevance|evidence"]["articles_in_different_partitions"] == 1
    assert "relevance:test & evidence:train" in r["pairwise"]["relevance|evidence"]["detail"]


def _straddles(fr, gr, res):
    part = {i: p for p, v in res.partitions.items() for i in v}
    pa = np.array([{"train": 0, "valid": 1, "test": 2}.get(part.get(a), -1) for a in fr["article_id"]])
    seen: dict = {}
    for g, p in zip(gr.group_of, pa):
        if p >= 0:
            seen.setdefault(int(g), set()).add(int(p))
    return sum(1 for v in seen.values() if len(v) > 1)


def test_holdout_source_integrity_no_group_straddles_and_holdout_absent_from_train():
    fr, ev, res_a, gr, *_ = _build()
    res = holdout_split(fr, gr.group_of, "H1_source", seed=13)
    frx = fr.set_index("article_id")
    assert set(frx.loc[res.partitions["test"], "source"]) == {"bdnews24"}
    assert "bdnews24" not in set(frx.loc[res.partitions["train"] + res.partitions["valid"], "source"])
    assert _straddles(fr, gr, res) == 0
    assert set(res.partitions["train"]).isdisjoint(res.partitions["valid"])
    # planted exact duplicate pair 10 (bdnews24? i%4==2 -> thedailystar) etc: dropped members are counted, never silently lost
    n_all = sum(len(v) for v in res.partitions.values()) + sum(len(v) for v in res.dropped.values())
    assert n_all == len(fr)


def test_holdout_language_and_temporal_designs():
    fr, ev, res_a, gr, *_ = _build()
    h2 = holdout_split(fr, gr.group_of, "H2_language_source", seed=13)
    frx = fr.set_index("article_id")
    assert set(frx.loc[h2.partitions["test"], "source"]) <= set(ENGLISH_SOURCES)
    assert not set(frx.loc[h2.partitions["train"] + h2.partitions["valid"], "source"]) & set(ENGLISH_SOURCES)
    assert _straddles(fr, gr, h2) == 0
    fr2 = fr.copy()
    fr2.loc[3, "published_at"] = pd.NaT
    h3 = holdout_split(fr2, gr.group_of, "H3_temporal", seed=13)
    f2 = fr2.set_index("article_id")
    assert (pd.to_datetime(f2.loc[h3.partitions["test"], "published_at"], utc=True) >= pd.Timestamp("2020-01-01", tz="UTC")).all()
    pool = pd.to_datetime(f2.loc[h3.partitions["train"] + h3.partitions["valid"], "published_at"], utc=True)
    assert (pool < pd.Timestamp("2020-01-01", tz="UTC")).all()
    assert fr2["article_id"].iat[3] in h3.dropped["unknown_publication_date"]
    assert _straddles(fr2, gr, h3) == 0
    test_m, excl = holdout_masks(fr2, "H3_temporal")
    assert excl.sum() == 1 and not (test_m & excl).any()


def test_holdout_drops_pool_member_of_straddling_group():
    fr, ev, res_a, gr, *_ = _build()
    # articles 10 (thedailystar) and 11 are exact duplicates; make 11 a bdnews24 article -> H1 test, 10 must be dropped
    fr = fr.copy()
    fr.loc[11, "source"] = "bdnews24"
    gr2 = _build(fr=fr)[3]
    res = holdout_split(fr, gr2.group_of, "H1_source", seed=13)
    assert fr["article_id"].iat[11] in res.partitions["test"]
    assert fr["article_id"].iat[10] in res.dropped["pool_member_of_group_with_holdout_member"]
    assert res.stats["pool_rows_dropped_straddling_groups"] >= 1


def test_macro_f1_stat_skips_types_without_positives():
    truth = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0]])
    pred = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    f = macro_f1_stat(pred, truth)
    assert abs(f(np.arange(3)) - 2 / 3) < 1e-9          # only the accident type has positives: F1 = 2*1/(2*1+0+1)
    assert f(np.array([2])) is None
