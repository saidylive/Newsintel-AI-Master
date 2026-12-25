"""Evidence-selection v3 split policy.

The v2 evidence split is already document-level (0 document-id overlap) and that partition is
**kept**: every row of a document stays in the partition it was in (so target/evidence instances
of one document never separate).  What remains is *content* leakage through repeated sentences
across different documents (FEVER / HotpotQA / Re-DocRED boilerplate, syndicated news).

1. Documents are linked when they share a normalised sentence of >= ``min_chars`` characters;
   connected components (union-find) are computed and the size of the giant component is
   reported.
2. If the giant component holds < ``giant_max_frac`` (default 10 %) of the documents the data is
   re-grouped by component (each component is moved wholly to the partition holding the majority
   of its rows, ties -> earliest of train>valid>test).
3. Otherwise (the case on the real data) the **filter policy** is used: rows of valid/test whose
   normalised sentence — or any near-duplicate sentence (5-word-shingle Jaccard >= threshold) —
   occurs in an *earlier* partition (train > valid > test) are DROPPED from the later partition,
   whatever their length.  Drop counts are reported by reason and length class.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .assign import SPLITS
from .grouping import UnionFind, near_duplicate_pairs, normalize_text, partition_group_counts, shingles
from .manifest import SplitResult

DEFAULT_CONFIG = {"min_chars": 30, "giant_max_frac": 0.10, "shingle_k": 5, "threshold": 0.8,
                  "max_block": 2000, "near_duplicates": True, "policy": "auto"}


def components(df: pd.DataFrame, norms: list[str], min_chars: int):
    """Document components linked by shared normalised sentences. -> (doc_codes, comp_label_per_doc)."""
    cat = df["document_id"].astype("category")
    codes = cat.cat.codes.to_numpy()
    nd = len(cat.cat.categories)
    uf = UnionFind(nd)
    first: dict[str, int] = {}
    for c, s in zip(codes, norms):
        if len(s) < min_chars:
            continue
        if s in first:
            uf.union(first[s], int(c))
        else:
            first[s] = int(c)
    roots = np.array(uf.labels())
    _, comp = np.unique(roots, return_inverse=True)
    return codes, comp


def build_evidence_split(df: pd.DataFrame, seed: int = 13, **cfg) -> SplitResult:
    c = {**DEFAULT_CONFIG, **cfg}
    idx = df.index.to_numpy()
    norms = [normalize_text(s) for s in df["sentence"]]
    orig = df["orig_split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy()
    codes, comp = components(df, norms, c["min_chars"])
    nd = len(comp)
    sizes = np.bincount(comp)
    giant_frac = float(sizes.max() / nd)
    policy = c["policy"]
    if policy == "auto":
        policy = "regroup_components" if giant_frac < c["giant_max_frac"] else "filter"
    stats = {"rows_total": len(df), "documents": int(nd), "components": int(len(sizes)),
             "components_gt1_doc": int((sizes > 1).sum()), "giant_component_docs": int(sizes.max()),
             "giant_component_frac": round(giant_frac, 4), "policy_used": policy,
             "documents_in_multi_doc_components": int(sizes[sizes > 1].sum())}
    dropped: dict[str, list[int]] = defaultdict(list)
    notes = []

    if policy == "regroup_components":
        row_comp = comp[codes]
        part = np.empty(len(df), dtype=np.int64)
        best = {}
        for g in np.unique(row_comp):
            m = row_comp == g
            cnt = np.bincount(orig[m], minlength=3)
            best[g] = int(np.argmax(cnt))
        part = np.array([best[g] for g in row_comp])
        stats["rows_moved_from_original_partition"] = int((part != orig).sum())
    else:
        part = orig.copy()
        # earliest partition containing each unique normalised sentence
        uniq: dict[str, int] = {}
        row_u = np.empty(len(df), dtype=np.int64)
        for i, s in enumerate(norms):
            row_u[i] = uniq.setdefault(s if s else "\x00raw:" + str(df["sentence"].iat[i]), len(uniq))
        keys = list(uniq)
        pset = np.full((len(keys), 3), False)
        pset[row_u, orig] = True
        earliest_exact = np.where(pset.any(1), pset.argmax(1), 9)      # argmax gives first True
        earliest_any = earliest_exact.copy()
        near_pairs = 0
        if c["near_duplicates"]:
            sets = [shingles(k, c["shingle_k"]) if not k.startswith("\x00raw:") and len(k) >= c["min_chars"]
                    else frozenset() for k in keys]
            pairs, st = near_duplicate_pairs(sets, c["threshold"], c["max_block"])
            stats["near_dup_search"] = st
            near_pairs = len(pairs)
            for i, j, _ in pairs:
                e = min(earliest_exact[i], earliest_exact[j])
                earliest_any[i] = min(earliest_any[i], earliest_exact[j])
                earliest_any[j] = min(earliest_any[j], earliest_exact[i])
        stats["near_duplicate_sentence_pairs"] = near_pairs
        drop_exact = earliest_exact[row_u] < orig
        drop_any = earliest_any[row_u] < orig
        drop_near = drop_any & ~drop_exact
        long_ = np.array([len(s) >= c["min_chars"] for s in norms])
        for name, m in (("sentence_in_earlier_partition", drop_exact), ("near_duplicate_sentence_in_earlier_partition", drop_near)):
            dropped[name] = [int(i) for i in idx[m]]
            stats[f"dropped_{name}_len_ge_min_chars"] = int((m & long_).sum())
            stats[f"dropped_{name}_len_lt_min_chars"] = int((m & ~long_).sum())
        part = np.where(drop_any, -1, part)
    parts = {s: [int(i) for i in idx[part == k]] for k, s in enumerate(SPLITS)}
    stats["dropped_total"] = int(sum(len(v) for v in dropped.values()))
    # groups == documents for this dataset (document-level split); components reported separately
    stats["groups_per_partition_original"] = partition_group_counts(codes, orig)
    stats["groups_per_partition_v3"] = partition_group_counts(codes, part)
    stats["group_definition"] = "document_id"
    return SplitResult("evidence", "row_index", parts, dict(dropped), {**c, "policy_used": policy, "seed": seed},
                       stats, notes + [f"policy={policy}; document partitions of v2 kept."])
