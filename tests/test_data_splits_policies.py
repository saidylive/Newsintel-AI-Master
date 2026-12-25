"""Synthetic tests for the per-dataset v3 split policies (Bengali text included)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data_splits.split_articles import build_articles_split
from ml.data_splits.split_evidence import build_evidence_split
from ml.data_splits.split_ner import build_ner_split
from data_splits_synth import _ner_df, _re_df, _ev_df, _art_df
from ml.data_splits.split_re import build_re_split

def test_ner_wikiann_partitions_preserved_and_cross_dups_dropped():
    df = _ner_df()
    res = build_ner_split(df, seed=3)
    part_of = {i: p for p, ids in res.partitions.items() for i in ids}
    wiki = df[df["source"].str.startswith("wikiann")]
    exp = {"wikiann_train": "train", "wikiann_validation": "valid", "wikiann_test": "test"}
    for i, s in zip(wiki.index, wiki["source"]):
        if i in part_of:
            assert part_of[i] == exp[s]
    dup_test = df.index[(df["source"] == "wikiann_test") & (df["tokens"].map(tuple) == ("Same", "Sentence", "here"))][0]
    assert dup_test in res.dropped["duplicate_of_earlier_partition"] and dup_test not in part_of
    bn_test = df.index[(df["source"] == "wikiann_test") & (df["lang"] == "bn")][0]
    assert bn_test in res.dropped["duplicate_of_earlier_partition"]      # Bengali duplicate (valid before test)


def test_ner_no_token_sequence_crosses_partitions_and_conflicts_not_in_eval():
    df = _ner_df()
    res = build_ner_split(df, seed=3)
    seen = {}
    for p, ids in res.partitions.items():
        for i in ids:
            seen.setdefault(tuple(df.at[i, "tokens"]), set()).add(p)
    assert all(len(v) == 1 for v in seen.values())
    conf = [i for i in df.index if tuple(df.at[i, "tokens"]) == ("Conflict", "token", "row")]
    kept_eval = [i for p in ("valid", "test") for i in res.partitions[p] if i in conf]
    assert not kept_eval
    assert res.stats["conflicting_token_sequences"] >= 1


def test_ner_deterministic_and_seed_changes_news_split():
    df = _ner_df()
    a, b, c = build_ner_split(df, seed=1), build_ner_split(df, seed=1), build_ner_split(df, seed=2)
    assert a.partitions == b.partitions
    assert a.partitions != c.partitions


def test_re_sentence_integrity_and_triples_never_cross():
    df = _re_df()
    res = build_re_split(df, seed=4)
    part_of = {i: p for p, ids in res.partitions.items() for i in ids}
    assert len(part_of) == len(df)
    from ml.data_splits.grouping import normalize_text
    by_sent = {}
    for i, t in zip(df.index, df["text"]):
        by_sent.setdefault(normalize_text(t), set()).add(part_of[i])
    assert all(len(v) == 1 for v in by_sent.values())
    near = df.index[-1]
    sib = df.index[5]
    assert part_of[near] == part_of[sib]                  # near-duplicate sentence shares the partition
    assert res.stats["groups_spanning_partitions_original"] > 0
    sizes = {p: len(v) for p, v in res.partitions.items()}
    assert sizes["train"] > sizes["valid"] > 0 and sizes["test"] > 0


def test_evidence_filter_policy_drops_later_copies_and_keeps_documents_whole():
    df = _ev_df()
    res = build_evidence_split(df, giant_max_frac=0.01)    # force the filter policy
    assert res.stats["policy_used"] == "filter"
    kept = {i: p for p, ids in res.partitions.items() for i in ids}
    docs = {}
    for i, p in kept.items():
        docs.setdefault(df.at[i, "document_id"], set()).add(p)
    assert all(len(v) == 1 for v in docs.values())         # one partition per document
    boiler = df.index[df["sentence"].str.startswith("this long boilerplate")]
    assert [i in kept for i in boiler] == [True, False, False]
    sent_parts = {}
    for i, p in kept.items():
        sent_parts.setdefault(df.at[i, "sentence"], set()).add(p)
    assert all(len(v) == 1 for v in sent_parts.values())


def test_evidence_regroup_policy_moves_component_wholly():
    df = _ev_df()
    res = build_evidence_split(df, giant_max_frac=0.9)     # giant component is small -> regroup
    assert res.stats["policy_used"] == "regroup_components"
    kept = {i: p for p, ids in res.partitions.items() for i in ids}
    assert len(kept) == len(df) and not res.dropped
    comp_docs = {"doc1", "doc45", "doc55"}
    assert len({kept[i] for i in df.index[df["document_id"].isin(comp_docs)]}) == 1


def test_articles_groups_never_cross_partitions():
    df = _art_df()
    res = build_articles_split(df.assign(relevant=1, has_accident=False, has_disaster=False, has_crime=False,
                                         has_crop_report=False, no_event=False), seed=9)
    part_of = {a: p for p, ids in res.partitions.items() for a in ids}
    assert len(part_of) == len(df)
    must_together = [(10, 11), (20, 21), (30, 31), (40, 41), (40, 51)]
    for a, b in must_together:
        assert part_of[df.at[a, "article_id"]] == part_of[df.at[b, "article_id"]], (a, b)
    sizes = {p: len(v) for p, v in res.partitions.items()}
    assert 0.7 < sizes["train"] / len(df) < 0.9 and sizes["valid"] > 20 and sizes["test"] > 20


def test_articles_seed_determinism():
    df = _art_df().assign(relevant=1, has_accident=False, has_disaster=False, has_crime=False,
                          has_crop_report=False, no_event=False)
    assert build_articles_split(df, seed=1).partitions == build_articles_split(df, seed=1).partitions
    assert build_articles_split(df, seed=1).partitions != build_articles_split(df, seed=2).partitions
