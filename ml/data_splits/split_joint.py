"""JOINT article-level split (preprint v0.4) + source / temporal hold-out designs.

Problem fixed here
    The v3 splits (``split_articles`` for relevance/event-type, ``split_evidence`` for evidence)
    were each leakage-controlled *separately*.  The NEWS-domain evidence documents are Pass-1
    articles (``document_id`` == ``article_id``), so the evidence partition and the relevance
    partition disagreed on which articles are train/valid/test (cross-task contamination).

What this module does
    1. ONE article partition for relevance, event type and the news evidence documents:
       articles are grouped (union-find) by exact normalised text, 5-word-shingle Jaccard >= 0.8
       near-duplicates, the cross-prefix id suffix, the stage-11 incident key
       (type|subtype|geonames id|published date; resolved location + known date only) and -- new --
       by shared normalised sentences (>= 30 chars) of their evidence documents (syndicated
       copies).  Groups are assigned wholly to train/valid/test by the stratified greedy assigner
       (``assign.assign_groups``; strata = event combination, language, has-evidence-document).
       Every evidence row of a news document inherits its article's partition.
    2. PUBLIC evidence documents (fever / hotpot / redocred, no article ids) are grouped by shared
       normalised sentences (components as in ``split_evidence``) and assigned independently.
    3. The v3 sentence FILTER policy is then applied to ALL evidence rows (valid/test rows whose
       normalised sentence, or a near-duplicate sentence, occurs in an earlier partition are
       dropped).
    4. Three hold-out designs for relevance / event type (``holdout_split``): H1 source
       (bdnews24 = test), H2 language/source (English sources = test), H3 temporal
       (<= 2019 train/valid, >= 2020 test).  Pool members of any group that also has a hold-out
       member are DROPPED (counted), so no group straddles train/valid and test.

NER / RE news rows carry no article ids and are NOT touched (their v3 splits stay as they are).
Deterministic for a given seed (13).  Nothing here writes text; text only lives in the frame.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .assign import SPLITS, assign_groups
from .grouping import group_texts, normalize_text, partition_group_counts
from .io import source_files
from .manifest import SplitResult
from .split_articles import DEFAULT_CONFIG as ART_DEFAULT
from .split_articles import load_article_frame
from .split_evidence import build_evidence_split, components

JOINT_VERSION = "joint_v4"
DEFAULT_CONFIG = {**ART_DEFAULT, "link_evidence_sentences": True, "evidence_min_chars": 30,
                  "public_fractions": [0.8, 0.1, 0.1]}
ENGLISH_SOURCES = ("thedailystar", "thefinancialexpress", "newagebd", "unknown")
TEMPORAL_CUTOFF = pd.Timestamp("2020-01-01", tz="UTC")
HOLDOUT_DESIGNS = ("H1_source", "H2_language_source", "H3_temporal")


# --------------------------------------------------------------------------- loading
def load_joint_frame(root):
    """Article frame (text PRIVATE) + ``published_at``.  -> (frame, info)."""
    import pyarrow.parquet as pq
    fr, info = load_article_frame(root)
    need = set(fr["article_id"])
    pub: dict = {}
    for b in pq.ParquetFile(source_files(root, "articles")["cleaned"]).iter_batches(
            batch_size=50000, columns=["article_id", "published_at"]):
        d = b.to_pandas()
        d = d[d["article_id"].isin(need)]
        for a, p in zip(d["article_id"], d["published_at"]):
            pub.setdefault(a, p)
    fr["published_at"] = fr["article_id"].map(pub)
    return fr, info


# --------------------------------------------------------------------------- article groups
def _sentence_keys_by_article(ev: pd.DataFrame | None, article_ids, min_chars: int) -> list[list[str]]:
    """Per article (aligned with ``article_ids``): hashes of long normalised evidence sentences."""
    pos = {a: i for i, a in enumerate(article_ids)}
    out: list[list[str]] = [[] for _ in article_ids]
    if ev is None:
        return out
    news = ev[ev["source"] == "newsintel"]
    for doc, s in zip(news["document_id"], news["sentence"]):
        i = pos.get(doc)
        if i is None:
            continue
        n = normalize_text(s)
        if len(n) >= min_chars:
            out[i].append(hashlib.md5(n.encode("utf-8")).hexdigest()[:16])
    return out


def article_groups(fr: pd.DataFrame, ev: pd.DataFrame | None = None, **cfg):
    """Union-find groups of articles. -> GroupResult (``group_of`` aligned with ``fr`` rows)."""
    c = {**DEFAULT_CONFIG, **cfg}
    extra = [[s for s in fr["suffix"]]] if c["link_id_suffix"] else []
    multi = [list(fr["incidents"])] if c["link_incidents"] else []
    if c["link_evidence_sentences"] and ev is not None:
        multi.append(_sentence_keys_by_article(ev, fr["article_id"].tolist(), c["evidence_min_chars"]))
    return group_texts(fr["text"].tolist(), shingle_k=c["shingle_k"], threshold=c["threshold"],
                       max_block=c["max_block"], extra_link_keys=extra, extra_link_multi=multi)


def _strata_matrix(fr: pd.DataFrame, group_of: np.ndarray, G: int, has_evid: np.ndarray | None):
    combos = sorted(fr["combo"].unique())
    langs = sorted(fr["language"].fillna("unknown").unique())
    classes = ["rows"] + [f"combo:{x}" for x in combos] + [f"lang:{x}" for x in langs]
    w = [1.0] + [1.0] * len(combos) + [0.5] * len(langs)
    if has_evid is not None:
        classes.append("has_evidence_doc")
        w.append(0.5)
    cidx = {k: i for i, k in enumerate(classes)}
    M = np.zeros((G, len(classes)))
    np.add.at(M, (group_of, 0), 1)
    np.add.at(M, (group_of, fr["combo"].map(lambda x: cidx[f"combo:{x}"]).to_numpy()), 1)
    np.add.at(M, (group_of, fr["language"].fillna("unknown").map(lambda x: cidx[f"lang:{x}"]).to_numpy()), 1)
    if has_evid is not None:
        np.add.at(M, (group_of, cidx["has_evidence_doc"]), has_evid.astype(float))
    return M, np.array(w), classes


def build_joint_articles(fr: pd.DataFrame, ev: pd.DataFrame | None, seed: int = 13, **cfg):
    """-> (SplitResult for articles, GroupResult)."""
    c = {**DEFAULT_CONFIG, **cfg}
    gr = article_groups(fr, ev, **c)
    group_of, G = gr.group_of, gr.n_groups
    evid_docs = set(ev.loc[ev["source"] == "newsintel", "document_id"]) if ev is not None else set()
    has_evid = fr["article_id"].isin(evid_docs).to_numpy()
    M, w, classes = _strata_matrix(fr, group_of, G, has_evid if ev is not None else None)
    a = assign_groups(M, c["fractions"], seed=seed, weights=w)
    row_part = a[group_of]
    ids = fr["article_id"].to_numpy()
    parts = {s: [str(i) for i in ids[row_part == k]] for k, s in enumerate(SPLITS)}
    sizes = np.bincount(group_of)
    stats = {"rows_total": int(len(fr)), "groups": int(G), "grouping": gr.stats,
             "groups_per_partition": partition_group_counts(group_of, row_part),
             "articles_with_evidence_document": int(has_evid.sum()),
             "largest_group_rows": int(sizes.max()),
             "stratification_classes": classes,
             "target_fractions": c["fractions"],
             "actual_fractions": {s: round(len(v) / len(fr), 4) for s, v in parts.items()}}
    return SplitResult("articles", "article_id", parts, {}, {**c, "seed": seed}, stats,
                       ["ONE partition for relevance, event type and the news evidence documents."]), gr


# --------------------------------------------------------------------------- evidence
def build_joint_evidence(ev: pd.DataFrame, art_part: dict[str, int], seed: int = 13, **cfg) -> SplitResult:
    """Partition evidence rows: news docs follow their article, public docs by sentence components,
    then the sentence filter policy over ALL rows.  ``ev.index`` must be the global row index."""
    c = {**DEFAULT_CONFIG, **cfg}
    norms = [normalize_text(s) for s in ev["sentence"]]
    part = np.full(len(ev), -1, dtype=np.int64)
    is_news = (ev["source"] == "newsintel").to_numpy()
    mapped = ev["document_id"].map(art_part)
    news_mapped = is_news & mapped.notna().to_numpy()
    part[news_mapped] = mapped[news_mapped].astype(int).to_numpy()
    free = np.flatnonzero(part < 0)                    # public rows + (unexpected) unmapped news rows
    stats: dict = {"news_rows": int(is_news.sum()), "news_rows_inherit_article_partition": int(news_mapped.sum()),
                   "rows_assigned_independently": int(len(free)),
                   "news_rows_without_article": int((is_news & ~news_mapped).sum())}
    if len(free):
        sub = ev.iloc[free].reset_index(drop=True)
        codes, comp = components(sub, [norms[i] for i in free], c["evidence_min_chars"])
        row_comp = comp[codes]
        G = int(row_comp.max()) + 1
        srcs = sorted(sub["source"].unique())
        cls = ["rows"] + [f"source:{s}" for s in srcs] + ["label1"]
        M = np.zeros((G, len(cls)))
        np.add.at(M, (row_comp, 0), 1)
        np.add.at(M, (row_comp, sub["source"].map(lambda s: 1 + srcs.index(s)).to_numpy()), 1)
        np.add.at(M, (row_comp, len(cls) - 1), (sub["label"].astype(int) == 1).to_numpy().astype(float))
        a = assign_groups(M, c["public_fractions"], seed=seed)
        part[free] = a[row_comp]
        gs = np.bincount(row_comp)
        stats["independent_groups"] = int(G)
        stats["independent_largest_group_rows"] = int(gs.max())
        stats["independent_largest_group_frac_rows"] = round(float(gs.max() / len(free)), 4)
        stats["independent_rows_per_partition_before_filter"] = {
            s: int((part[free] == k).sum()) for k, s in enumerate(SPLITS)}
    ev2 = ev.copy()
    ev2["orig_split"] = [SPLITS[p] for p in part]
    res = build_evidence_split(ev2, seed=seed, policy="filter", min_chars=c["evidence_min_chars"])
    stats["rows_per_partition_before_filter"] = {s: int((part == k).sum()) for k, s in enumerate(SPLITS)}
    stats["filter_stats"] = res.stats
    stats["news_rows_kept_per_partition"] = {s: int(is_news[res.partitions[s]].sum()) for s in SPLITS}
    stats["news_rows_dropped"] = int(sum(is_news[v].sum() for v in res.dropped.values()))
    stats["public_rows_dropped"] = int(res.stats["dropped_total"] - stats["news_rows_dropped"])
    nd_before = ev.loc[is_news, "document_id"].nunique()
    kept_docs = set(ev.loc[np.concatenate([res.partitions[s] for s in SPLITS]).astype(int), "document_id"][
        is_news[np.concatenate([res.partitions[s] for s in SPLITS]).astype(int)]])
    stats["news_documents_before"] = int(nd_before)
    stats["news_documents_with_any_row_kept"] = int(len(kept_docs))
    return SplitResult("evidence", "row_index", res.partitions, res.dropped,
                       {**c, "seed": seed, "policy_used": "assign+filter"}, stats,
                       ["news docs inherit article partition; public docs assigned by sentence components; "
                        "then v3 filter policy over all rows."])


# --------------------------------------------------------------------------- hold-outs
def _crosstab(df: pd.DataFrame, a: str, b: str) -> dict:
    ct = pd.crosstab(df[a].fillna("NA").astype(str), df[b].fillna("NA").astype(str))
    return {str(i): {str(j): int(v) for j, v in row.items()} for i, row in ct.iterrows()}


def holdout_masks(fr: pd.DataFrame, design: str) -> tuple[np.ndarray, np.ndarray]:
    """-> (is_test_designated, is_excluded) boolean arrays aligned with ``fr``."""
    n = len(fr)
    if design == "H1_source":
        return (fr["source"] == "bdnews24").to_numpy(), np.zeros(n, dtype=bool)
    if design == "H2_language_source":
        return fr["source"].isin(ENGLISH_SOURCES).to_numpy(), np.zeros(n, dtype=bool)
    if design == "H3_temporal":
        pub = pd.to_datetime(fr["published_at"], utc=True)
        nat = pub.isna().to_numpy()
        test = (pub >= TEMPORAL_CUTOFF).to_numpy() & ~nat
        return test, nat
    raise ValueError(design)


def holdout_split(fr: pd.DataFrame, group_of: np.ndarray, design: str, seed: int = 13,
                  valid_fraction: float = 1 / 9) -> SplitResult:
    """Source / language / temporal hold-out with grouped integrity.

    test = designated rows.  Pool rows (not designated) that share a group with any designated row
    are DROPPED.  Remaining pool groups are split train/valid by the stratified grouped assigner.
    Rows with unknown date (H3) are excluded and counted.
    """
    test_m, excl = holdout_masks(fr, design)
    G = int(group_of.max()) + 1
    g_has_test = np.zeros(G, dtype=bool)
    g_has_test[group_of[test_m]] = True
    straddle_rows = ~test_m & ~excl & g_has_test[group_of]
    # excluded rows whose group has a test member are also not usable (kept out anyway)
    pool = ~test_m & ~excl & ~straddle_rows
    # NOTE: an excluded (unknown-date) row cannot pull a group out of the pool: it is simply absent.
    pool_idx = np.flatnonzero(pool)
    sub = fr.iloc[pool_idx].reset_index(drop=True)
    pg = group_of[pool_idx]
    uniq, inv = np.unique(pg, return_inverse=True)
    M, w, classes = _strata_matrix(sub, inv, len(uniq), None)
    a = assign_groups(M, (1 - valid_fraction, valid_fraction, 0.0), seed=seed, weights=w)
    prow = a[inv]
    ids = fr["article_id"].to_numpy()
    parts = {"train": [str(i) for i in ids[pool_idx][prow == 0]],
             "valid": [str(i) for i in ids[pool_idx][prow == 1]],
             "test": [str(i) for i in ids[test_m]]}
    dropped = {"pool_member_of_group_with_holdout_member": [str(i) for i in ids[straddle_rows]]}
    if excl.any():
        dropped["unknown_publication_date"] = [str(i) for i in ids[excl]]
    row_part = np.full(len(fr), -1)
    row_part[pool_idx] = prow
    row_part[test_m] = 2
    assert not (row_part[pool_idx] == 2).any()
    ctab = {}
    fr2 = fr.copy()
    fr2["_part"] = np.where(row_part >= 0, np.array(SPLITS + ("",))[np.maximum(row_part, 0)], "dropped")
    fr2["year"] = pd.to_datetime(fr2["published_at"], utc=True).dt.year.astype("Int64").astype(str)
    for a_, b_ in (("source", "language"), ("year", "language"), ("year", "source"), ("_part", "source"),
                   ("_part", "language")):
        ctab[f"{a_}_x_{b_}"] = _crosstab(fr2, a_, b_)
    sizes = np.bincount(group_of)
    stats = {"design": design, "rows_total": int(len(fr)), "rows_designated_test": int(test_m.sum()),
             "rows_excluded_unknown_date": int(excl.sum()),
             "pool_rows_dropped_straddling_groups": int(straddle_rows.sum()),
             "groups_straddling": int((g_has_test & np.bincount(group_of[~test_m & ~excl], minlength=G).astype(bool)).sum()),
             "pool_groups": int(len(uniq)), "largest_group_rows": int(sizes.max()),
             "groups_per_partition": partition_group_counts(group_of, row_part),
             "target_valid_fraction_of_pool": round(valid_fraction, 4),
             "crosstabs": ctab,
             "partition_sizes": {s: len(v) for s, v in parts.items()}}
    return SplitResult(f"holdout_{design}", "article_id", parts, dropped,
                       {"design": design, "seed": seed, "valid_fraction": valid_fraction,
                        "english_sources": list(ENGLISH_SOURCES), "temporal_cutoff": str(TEMPORAL_CUTOFF)}, stats,
                       [HOLDOUT_NOTES[design]])


HOLDOUT_NOTES = {
    "H1_source": "test = all bdnews24 articles (Bengali, 2007-2019); train/valid = other sources.",
    "H2_language_source": "test = all English sources (thedailystar, thefinancialexpress, newagebd, unknown); "
                          "train/valid = Bengali sources (bdnews24, bdpratidin) + any non-listed source.",
    "H3_temporal": "train/valid published <= 2019-12-31, test >= 2020-01-01. ERA, LANGUAGE AND SOURCE ARE "
                   "CONFOUNDED (see crosstabs): a drop in test score cannot be attributed to time alone.",
}


def class_balance(fr_part: pd.DataFrame) -> dict:
    """Aggregate class / language / source counts of a partition frame (no text)."""
    return {"n": int(len(fr_part)), "relevant": int(fr_part["relevant"].astype(int).sum()),
            "combo": {k: int(v) for k, v in Counter(fr_part["combo"]).items()},
            "language": {str(k): int(v) for k, v in Counter(fr_part["language"].fillna("unknown")).items()},
            "source": {str(k): int(v) for k, v in Counter(fr_part["source"].fillna("unknown")).items()}}
