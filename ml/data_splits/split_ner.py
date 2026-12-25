"""NER v3 split policy.

Policy (documented in ``research_reports/preprint_v0.3/_agent_notes/splits.md``):

1. **External partitions are preserved.**  WikiANN rows keep their ORIGINAL partition, taken
   from the ``source`` tag (``wikiann_train``->train, ``wikiann_validation``->valid,
   ``wikiann_test``->test) — *not* from the pooled/reshuffled v2 files they currently sit in.
2. **Duplicate groups never cross partitions.**  Rows are grouped by normalised token sequence
   (exact) and by token-trigram Jaccard >= ``threshold`` (near-duplicate).  A group whose
   WikiANN rows lie in several original partitions is assigned wholly to the earliest of
   train > valid > test; the copies in later partitions are DROPPED (counted per reason).
   News-domain rows (``newsintel_silver``, ``weak_dict``; no original partition) that fall in
   such a group follow the group.
3. **Conflicting-label duplicates** (identical raw token sequence, different tag sequences) are
   quantified; any such rows that would land in valid/test are dropped.
4. **News-domain groups** (no WikiANN member) are split group-wise ~80/10/10 on their own
   (stratified by source, language and entity-type presence) so a news-domain test split
   remains separately reportable.  The overall split therefore *deviates* from 80/10/10 by
   construction (it inherits the WikiANN partition ratios); the achieved ratios are reported.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .assign import SPLITS, assign_groups
from .grouping import group_texts, normalize_text, partition_group_counts
from .manifest import SplitResult

WIKIANN_PART = {"wikiann_train": 0, "wikiann_validation": 1, "wikiann_test": 2}
ENT_TYPES = ("PERSON", "ORG", "LOCATION", "DATE", "NUMBER", "QUANTITY", "VEHICLE", "CROP",
             "DISASTER_TYPE", "CRIME_TYPE", "FACILITY")

DEFAULT_CONFIG = {"shingle_k": 3, "threshold": 0.8, "max_block": 2000, "fractions": [0.8, 0.1, 0.1]}


def token_text(tokens) -> str:
    return " ".join(str(t) for t in tokens)


def entity_types(tags) -> set[str]:
    return {t[2:] for t in tags if isinstance(t, str) and t.startswith("B-")}


def build_ner_split(df: pd.DataFrame, seed: int = 13, **cfg) -> SplitResult:
    """``df``: rows with tokens, tags, lang, source (index = global row index, any order)."""
    c = {**DEFAULT_CONFIG, **cfg}
    idx = df.index.to_numpy()
    n = len(df)
    texts = [token_text(t) for t in df["tokens"]]
    gr = group_texts(texts, shingle_k=c["shingle_k"], threshold=c["threshold"],
                     max_block=c["max_block"])
    group_of = gr.group_of
    G = gr.n_groups
    fixed_part = df["source"].map(WIKIANN_PART).fillna(-1).astype(int).to_numpy()

    # earliest wikiann partition per group
    earliest = np.full(G, 9, dtype=np.int64)
    for g, p in zip(group_of, fixed_part):
        if p >= 0 and p < earliest[g]:
            earliest[g] = p
    grp_part = np.where(earliest < 9, earliest, -1)

    # stratified assignment of the pure news-domain groups
    free_groups = np.nonzero(grp_part < 0)[0]
    news_rows = np.nonzero(grp_part[group_of] < 0)[0]
    classes = ["rows", *[f"ent:{t}" for t in ENT_TYPES], "src:newsintel_silver", "src:weak_dict",
               "lang:bn", "lang:en"]
    cidx = {k: i for i, k in enumerate(classes)}
    pos_in_free = {int(g): i for i, g in enumerate(free_groups)}
    M = np.zeros((len(free_groups), len(classes)))
    for r in news_rows:
        gi = pos_in_free[int(group_of[r])]
        M[gi, 0] += 1
        for t in entity_types(df["tags"].iat[r]):
            if t in ENT_TYPES:
                M[gi, cidx[f"ent:{t}"]] += 1
        src = df["source"].iat[r]
        if f"src:{src}" in cidx:
            M[gi, cidx[f"src:{src}"]] += 1
        lk = f"lang:{df['lang'].iat[r]}"
        if lk in cidx:
            M[gi, cidx[lk]] += 1
    if len(free_groups):
        a = assign_groups(M, c["fractions"], seed=seed)
        grp_part[free_groups] = a

    row_part = grp_part[group_of].copy()
    dropped: dict[str, list[int]] = defaultdict(list)
    for r in range(n):
        p = fixed_part[r]
        if p >= 0 and p != row_part[r]:                      # wikiann copy in a later partition
            dropped["duplicate_of_earlier_partition"].append(int(idx[r]))
            row_part[r] = -1

    # conflicting labels (identical raw tokens, different tags) among retained rows
    by_tok: dict[tuple, set] = defaultdict(set)
    rows_of: dict[tuple, list[int]] = defaultdict(list)
    for r in range(n):
        if row_part[r] < 0:
            continue
        k = tuple(df["tokens"].iat[r])
        by_tok[k].add(tuple(df["tags"].iat[r]))
        rows_of[k].append(r)
    conflict_keys = [k for k, v in by_tok.items() if len(v) > 1]
    conflict_rows_train = conflict_rows_eval = 0
    for k in conflict_keys:
        for r in rows_of[k]:
            if row_part[r] == 0:
                conflict_rows_train += 1
            else:
                conflict_rows_eval += 1
                dropped["conflicting_labels_in_eval"].append(int(idx[r]))
                row_part[r] = -1

    parts = {s: [int(idx[r]) for r in np.nonzero(row_part == i)[0]] for i, s in enumerate(SPLITS)}
    for k in dropped:
        dropped[k] = sorted(dropped[k])

    # statistics
    orig_part = df["orig_split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy()
    stats = {
        "rows_total": n,
        "groups": G,
        "grouping": gr.stats,
        "groups_spanning_partitions_original": int(_spanning(group_of, orig_part, G)),
        "groups_per_partition_original": partition_group_counts(group_of, orig_part),
        "groups_per_partition_v3": partition_group_counts(group_of, row_part),
        "wikiann_groups_spanning_original_partitions": _wiki_span_count(group_of, fixed_part),
        "dropped_total": int(sum(len(v) for v in dropped.values())),
        "conflicting_token_sequences": len(conflict_keys),
        "conflict_rows_in_train_kept": conflict_rows_train,
        "conflict_rows_dropped_from_eval": conflict_rows_eval,
        "news_domain_groups": int(len(free_groups)),
        "news_domain_rows": int(len(news_rows)),
    }
    notes = ["WikiANN partitions restored from source tag; news-domain rows split group-wise 80/10/10."]
    return SplitResult("ner", "row_index", parts, dict(dropped), {**c, "seed": seed}, stats, notes)


def _spanning(group_of, part, G) -> int:
    seen: dict[int, set] = defaultdict(set)
    for g, p in zip(group_of, part):
        seen[int(g)].add(int(p))
    return sum(1 for v in seen.values() if len(v) > 1)


def _wiki_span_count(group_of, fixed_part) -> int:
    seen: dict[int, set] = defaultdict(set)
    for g, p in zip(group_of, fixed_part):
        if p >= 0:
            seen[int(g)].add(int(p))
    return sum(1 for v in seen.values() if len(v) > 1)
