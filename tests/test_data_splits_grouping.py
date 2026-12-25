"""Synthetic tests for ml.data_splits.grouping / assign (code behaviour only, not evidence)."""
from __future__ import annotations

import numpy as np

from ml.data_splits.assign import assign_groups
from ml.data_splits.grouping import (UnionFind, group_texts, link_rows_by_key, near_duplicate_pairs,
                                     partition_group_counts, shingles)

BN = "সাভারে ট্রাকের ধাক্কায় তিনজন নিহত হয়েছেন এবং আরও পাঁচজন আহত হয়েছেন বলে পুলিশ জানিয়েছে"


def _uniq(i, n=30):
    return " ".join(f"w{i}x{j}" for j in range(n))


def test_exact_groups_ignore_case_punctuation_and_bengali_kept():
    texts = [BN, BN + " !!", BN.upper(), "Heavy rain, flood.", "heavy   rain flood", _uniq(1)]
    g = group_texts(texts, near_duplicates=False).group_of
    assert g[0] == g[1] == g[2]
    assert g[3] == g[4]
    assert len({g[0], g[3], g[5]}) == 3


def test_bengali_vowel_signs_distinguish_texts():
    a, b = "সাভার দুর্ঘটনা", "সভর দরঘটন"
    g = group_texts([a, b], near_duplicates=False).group_of
    assert g[0] != g[1]


def test_near_duplicates_threshold_configurable():
    base = [f"t{j}" for j in range(40)]
    variant = base[:]
    variant[20] = "CHANGED"            # 1 token changed -> 5 of 36 shingles differ
    texts = [" ".join(base), " ".join(variant), _uniq(7)]
    loose = group_texts(texts, threshold=0.7).group_of
    strict = group_texts(texts, threshold=0.95).group_of
    assert loose[0] == loose[1] != loose[2]
    assert strict[0] != strict[1]


def test_shingle_size_configurable_for_short_sequences():
    a, b = "a b c d e f g", "a b c d e f h"
    assert group_texts([a, b], shingle_k=2, threshold=0.5).group_of[0] == group_texts([a, b], shingle_k=2, threshold=0.5).group_of[1]
    assert group_texts([a, b], shingle_k=2, threshold=0.9).group_of[0] != group_texts([a, b], shingle_k=2, threshold=0.9).group_of[1]


def test_punctuation_only_rows_not_merged():
    g = group_texts(["...", "!!!", "???"], near_duplicates=False).group_of
    assert len(set(g.tolist())) == 3


def test_extra_link_keys_and_multi_keys():
    texts = [_uniq(i) for i in range(6)]
    g = group_texts(texts, extra_link_keys=[["s1", "s1", None, None, None, None]],
                    extra_link_multi=[[["x"], ["y"], ["x", "y"], [], [], ["z"]]]).group_of
    assert g[0] == g[1] == g[2]          # suffix link + multi-key chain x/y via row 2
    assert g[3] != g[0] and g[5] != g[0] and g[3] != g[5]


def test_labels_are_stable_first_occurrence():
    g = group_texts([_uniq(1), _uniq(2), _uniq(1)], near_duplicates=False).group_of
    assert g.tolist() == [0, 1, 0]


def test_union_find_and_link_rows():
    uf = UnionFind(5)
    assert link_rows_by_key(uf, ["a", "a", None, "b", "a"]) == 2
    assert uf.find(0) == uf.find(4) and uf.find(2) != uf.find(0)


def test_near_duplicate_pairs_uses_prefix_filter_and_reports_skipped_blocks():
    sets = [shingles(" ".join(f"t{j}" for j in range(30)), 5)] * 3
    pairs, st = near_duplicate_pairs(list(sets), 0.8, max_block=2)
    assert st["blocks_skipped"] > 0 and not pairs          # incomplete search is visible
    pairs, st = near_duplicate_pairs(list(sets), 0.8, max_block=10)
    assert len(pairs) == 3 and st["blocks_skipped"] == 0


def _matrix(n=300):
    rng = np.random.default_rng(0)
    cls = rng.integers(0, 3, n)
    M = np.zeros((n, 4))
    M[:, 0] = 1
    M[np.arange(n), 1 + cls] = 1
    return M


def test_assign_groups_fractions_and_determinism_and_seed_sensitivity():
    M = _matrix()
    a1 = assign_groups(M, seed=5)
    a2 = assign_groups(M, seed=5)
    a3 = assign_groups(M, seed=6)
    assert (a1 == a2).all()
    assert not (a1 == a3).all()
    frac = np.bincount(a1, minlength=3) / len(a1)
    assert abs(frac[0] - 0.8) < 0.03 and abs(frac[1] - 0.1) < 0.03
    for c in (1, 2, 3):                      # stratified: every class present in valid and test
        for s in (1, 2):
            assert M[a1 == s, c].sum() > 0


def test_assign_respects_fixed_groups():
    M = _matrix(60)
    fixed = np.full(60, -1)
    fixed[:10] = 2
    a = assign_groups(M, seed=1, fixed=fixed)
    assert (a[:10] == 2).all()


def test_partition_group_counts_flags_spanning_groups():
    out = partition_group_counts([0, 0, 1, 2], [0, 2, 1, -1])
    assert out["groups_in_more_than_one_partition"] == 1 and out["train"] == 1 and out["test"] == 1
