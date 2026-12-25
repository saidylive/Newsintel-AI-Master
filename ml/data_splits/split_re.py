"""Relation-extraction v3 split policy.

The v2 files split *pair rows*, so 97.1 % of test pairs share their sentence with a training
pair.  There is no document id in the RE data, so the unit of grouping is the **sentence**:

* rows are grouped by exact normalised ``text`` (the passage the pair was drawn from) and by
  near-duplicate text (5-word shingle Jaccard >= ``threshold``);
* every pair of a sentence group lives in one partition (hence an identical
  (sentence, head, tail) triple can never cross partitions);
* groups are assigned greedily to ~80/10/10, stratified on relation label (weighted so rare
  relations are placed first), pair source and head/tail type presence.

Residual risk (cannot be controlled without document ids): different sentences of the same
source document (DocRED passages, silver-labelled news articles) may sit in different
partitions, and entity pairs / surface forms recur across partitions.  Both are measured by
the audit, not removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assign import SPLITS, assign_groups
from .grouping import group_texts, partition_group_counts
from .manifest import SplitResult

DEFAULT_CONFIG = {"shingle_k": 5, "threshold": 0.8, "max_block": 2000, "fractions": [0.8, 0.1, 0.1]}


def build_re_split(df: pd.DataFrame, seed: int = 13, **cfg) -> SplitResult:
    c = {**DEFAULT_CONFIG, **cfg}
    idx = df.index.to_numpy()
    gr = group_texts(df["text"].tolist(), shingle_k=c["shingle_k"], threshold=c["threshold"],
                     max_block=c["max_block"])
    group_of, G = gr.group_of, gr.n_groups
    rels = sorted(df["relation"].unique())
    srcs = sorted(df["source"].unique())
    classes = ["rows"] + [f"rel:{r}" for r in rels] + [f"src:{s}" for s in srcs]
    cidx = {k: i for i, k in enumerate(classes)}
    M = np.zeros((G, len(classes)))
    rel_col = df["relation"].map(lambda r: cidx[f"rel:{r}"]).to_numpy()
    src_col = df["source"].map(lambda r: cidx[f"src:{r}"]).to_numpy()
    np.add.at(M, (group_of, 0), 1)
    np.add.at(M, (group_of, rel_col), 1)
    np.add.at(M, (group_of, src_col), 1)
    a = assign_groups(M, c["fractions"], seed=seed)
    row_part = a[group_of]
    parts = {s: [int(i) for i in idx[row_part == k]] for k, s in enumerate(SPLITS)}
    orig = df["orig_split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy()
    seen: dict[int, set] = {}
    for g, p in zip(group_of, orig):
        seen.setdefault(int(g), set()).add(int(p))
    stats = {"rows_total": len(df), "groups": G, "grouping": gr.stats,
             "groups_per_partition_original": partition_group_counts(group_of, orig),
             "groups_per_partition_v3": partition_group_counts(group_of, row_part),
             "groups_spanning_partitions_original": sum(1 for v in seen.values() if len(v) > 1),
             "relations_in_data": rels}
    return SplitResult("re", "row_index", parts, {}, {**c, "seed": seed}, stats,
                       ["Sentence-grouped split; all pairs of a (near-)duplicate sentence share a partition."])
