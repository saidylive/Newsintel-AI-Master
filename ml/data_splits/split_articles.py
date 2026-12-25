"""Relevance + event-type v3 split policy (ONE shared article-level grouped split).

Unit = the Pass-1 article (11,240 rows, minus articles without body text).  Articles are grouped
(union-find) by

* exact normalised text of ``title + "\\n" + body`` (NFKC/casefold/punctuation-stripped),
* near-duplicate text (5-word shingle Jaccard >= ``threshold``, default 0.8),
* the cross-prefix id suffix (``kaggle__<h>`` / ``bdaily_en__<h>`` / ... with the same ``<h>``
  were ingested twice from different source datasets),
* the same *incident cluster*: the stage-11 clustering key ``(event_type, subtype, geonames_id,
  published date)`` recomputed from ``09_located_events.parquet`` (the 11_incidents parquets were
  not part of the intake).  Events with an unresolved location or unknown date are NOT linked
  (their stage-11 key is a catch-all bucket, not an incident), and this is counted.

Groups are assigned wholly to one partition by the stratified greedy assigner (80/10/10 target),
stratified by the event combination (no_event / accident / disaster / crime / combos /
crop_report) plus language (half weight).  The **event-type** dataset is the subset of the same
partition that the training notebook keeps (no_event or any of accident/disaster/crime;
crop-only dropped) — it therefore shares the group structure and can never leak through the
relevance split.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .assign import SPLITS, assign_groups
from .grouping import group_texts, normalize_text, partition_group_counts
from .io import (article_text, event_combo, pass1_frame, prefix_of, read_cleaned_subset,
                 source_files, suffix_of)
from .manifest import SplitResult

DEFAULT_CONFIG = {"shingle_k": 5, "threshold": 0.8, "max_block": 2000, "fractions": [0.8, 0.1, 0.1],
                  "link_incidents": True, "link_id_suffix": True}
_SUBTYPE_FIELD = {"accident": "accident_subtype", "disaster": "disaster_subtype",
                  "crime": "crime_subtype", "crop_report": "crop_name"}   # = cluster.py


def incident_keys_by_article(root, published: dict) -> tuple[dict[str, list[str]], dict]:
    """Stage-11 incident keys per article id (resolved-location + known-date events only)."""
    ev = pd.read_parquet(source_files(root, "articles")["located_events"],
                         columns=["article_id", "event_type", "event", "location_mention"])
    out: dict[str, list[str]] = defaultdict(list)
    n_unres = n_nodate = n_linkable = 0
    for r in ev.itertuples(index=False):
        loc = r.location_mention if isinstance(r.location_mention, dict) else None
        gid = loc.get("geonames_id") if loc else None
        pub = published.get(r.article_id)
        if gid is None:
            n_unres += 1
            continue
        if pub is None or pd.isna(pub):
            n_nodate += 1
            continue
        ev_d = dict(r.event)
        f = _SUBTYPE_FIELD.get(r.event_type)
        sub = str(ev_d.get(f)) if f and ev_d.get(f) is not None else "no_subtype"
        key = f"{r.event_type}|{sub}|gid_{gid}|{pd.Timestamp(pub).date().isoformat()}"
        out[r.article_id].append(key)
        n_linkable += 1
    return dict(out), {"events_total": int(len(ev)), "events_unresolved_location_not_linked": n_unres,
                       "events_without_date_not_linked": n_nodate, "events_linkable": n_linkable}


def load_article_frame(root):
    """-> (frame, info). ``frame`` has text (PRIVATE) and must never be written to reports."""
    p1 = pass1_frame(root)
    info = {"pass1_rows": int(len(p1))}
    need = set(p1["article_id"])
    cl = read_cleaned_subset(source_files(root, "articles")["cleaned"], need)
    # published_at for incident keys
    import pyarrow.parquet as pq
    pub: dict = {}
    for b in pq.ParquetFile(source_files(root, "articles")["cleaned"]).iter_batches(
            batch_size=50000, columns=["article_id", "published_at"]):
        d = b.to_pandas()
        d = d[d["article_id"].isin(need)]
        for a, p in zip(d["article_id"], d["published_at"]):
            pub.setdefault(a, p)
    dup_ids = int(cl["article_id"].duplicated().sum())
    info["cleaned_rows_matching_pass1_ids"] = int(len(cl))
    info["duplicate_ids_in_cleaned_subset"] = dup_ids
    cl = cl.drop_duplicates("article_id", keep="first")
    cl["text"] = [article_text(t, b) for t, b in zip(cl["title"], cl["body"])]
    fr = p1.merge(cl[["article_id", "text", "source", "language"]], on="article_id", how="left")
    has_text = fr["text"].notna() & (fr["text"].str.len() > 0)
    info["pass1_rows_without_text"] = int((~has_text).sum())
    fr = fr[has_text].reset_index(drop=True)
    fr["combo"] = [event_combo(r) for r in fr[["has_accident", "has_disaster", "has_crime", "has_crop_report"]]
                   .to_dict("records")]
    fr["relevant"] = (~fr["no_event"].astype(bool)).astype(int)
    fr["prefix"] = fr["article_id"].map(prefix_of)
    fr["suffix"] = fr["article_id"].map(suffix_of)
    inc, inc_info = incident_keys_by_article(root, pub)
    fr["incidents"] = fr["article_id"].map(lambda a: inc.get(a, []))
    info["incident_linking"] = inc_info
    info["articles_with_incident_key"] = int((fr["incidents"].map(len) > 0).sum())
    return fr, info


def build_articles_split(fr: pd.DataFrame, seed: int = 13, **cfg) -> SplitResult:
    c = {**DEFAULT_CONFIG, **cfg}
    n = len(fr)
    extra = []
    if c["link_id_suffix"]:
        extra.append([s for s in fr["suffix"]])
    multi = [list(fr["incidents"])] if c["link_incidents"] else []
    gr = group_texts(fr["text"].tolist(), shingle_k=c["shingle_k"], threshold=c["threshold"],
                     max_block=c["max_block"], extra_link_keys=extra, extra_link_multi=multi)
    group_of, G = gr.group_of, gr.n_groups
    combos = sorted(fr["combo"].unique())
    langs = sorted(fr["language"].fillna("unknown").unique())
    classes = ["rows"] + [f"combo:{x}" for x in combos] + [f"lang:{x}" for x in langs]
    cidx = {k: i for i, k in enumerate(classes)}
    w = np.array([1.0] + [1.0] * len(combos) + [0.5] * len(langs))
    M = np.zeros((G, len(classes)))
    np.add.at(M, (group_of, 0), 1)
    np.add.at(M, (group_of, fr["combo"].map(lambda x: cidx[f"combo:{x}"]).to_numpy()), 1)
    np.add.at(M, (group_of, fr["language"].fillna("unknown").map(lambda x: cidx[f"lang:{x}"]).to_numpy()), 1)
    a = assign_groups(M, c["fractions"], seed=seed, weights=w)
    row_part = a[group_of]
    ids = fr["article_id"].to_numpy()
    parts = {s: [str(i) for i in ids[row_part == k]] for k, s in enumerate(SPLITS)}
    # conflicting labels inside text-duplicate groups
    keyed = defaultdict(set)
    for t, y in zip(fr["text"], fr["combo"]):
        keyed[normalize_text(t)].add(y)
    conflicts = sum(1 for v in keyed.values() if len(v) > 1)
    lin = lineage_a_relevance(fr)
    orig_arr = np.full(n, -1)
    pos = {a: i for i, a in enumerate(ids.tolist())}
    for k, s_ in enumerate(SPLITS):
        for a_ in lin[s_]:
            orig_arr[pos[a_]] = k
    stats = {"rows_total": n, "groups": G, "grouping": gr.stats,
             "groups_per_partition_original_lineage_a_relevance": partition_group_counts(group_of, orig_arr),
             "groups_per_partition_v3": partition_group_counts(group_of, row_part),
             "groups_with_conflicting_combo_exact_text": conflicts,
             "group_size_hist": {str(k): int(v) for k, v in sorted(Counter(np.bincount(group_of).tolist()).items())[:15]}}
    return SplitResult("articles", "article_id", parts, {}, {**c, "seed": seed}, stats,
                       ["Shared grouped split for relevance and event type; event-type = kept-label subset."])


def lineage_a_relevance(fr: pd.DataFrame, seed: int = 13) -> dict[str, list[str]]:
    """Original relevance split (ml/training/train_event_detector.py:160-165) -> article ids."""
    from sklearn.model_selection import train_test_split
    y = fr["relevant"].to_numpy()
    idx = np.arange(len(fr))
    tr, tmp = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
    va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=y[tmp])
    ids = fr["article_id"].to_numpy()
    return {"train": ids[tr].tolist(), "valid": ids[va].tolist(), "test": ids[te].tolist()}


def lineage_a_event_type(fr: pd.DataFrame, seed: int = 13) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Original event-type split (ml/training/train_event_classifier.py:169-185) -> (ids, kept frame)."""
    from sklearn.model_selection import train_test_split
    flags = ["has_accident", "has_disaster", "has_crime"]
    kept = fr[fr["no_event"].astype(bool) | fr[flags].any(axis=1)].reset_index(drop=True)
    y = kept[flags].astype(int).to_numpy()
    combo = ["".join(map(str, r)) for r in y]
    cnt = Counter(combo)
    strat = [c if cnt[c] >= 4 else "rare" for c in combo]
    idx = np.arange(len(kept))
    tr, tmp = train_test_split(idx, test_size=0.2, random_state=seed, stratify=strat)
    st = [strat[i] for i in tmp]
    ct = Counter(st)
    st = [c if ct[c] >= 2 else "rare" for c in st]
    va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=st)
    ids = kept["article_id"].to_numpy()
    return {"train": ids[tr].tolist(), "valid": ids[va].tolist(), "test": ids[te].tolist()}, kept


def corpus_duplicate_report(root, batch_rows: int = 50000) -> dict:
    """Corpus-wide cross-source-identifier duplicate statistics (counts only, no text).

    * id-suffix groups across prefixes (same ``<hash>`` under different ``<prefix>__``),
    * exact normalised-text groups across the 685k cleaned articles spanning >1 prefix/source.
    """
    import hashlib

    import pyarrow.parquet as pq
    path = source_files(root, "articles")["cleaned"]
    ids, hashes, srcs = [], [], []
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["article_id", "title", "body", "source"]):
        d = b.to_pandas()
        for a, t, bd, s in zip(d["article_id"], d["title"], d["body"], d["source"]):
            ids.append(a)
            srcs.append(s)
            hashes.append(hashlib.sha1(normalize_text(f"{t or ''} {bd or ''}").encode()).hexdigest()[:16])
    n = len(ids)
    pref = [prefix_of(i) for i in ids]
    suf = [suffix_of(i) for i in ids]
    by_suf = defaultdict(list)
    for i, s in enumerate(suf):
        if s:
            by_suf[s].append(i)
    cross_suf = {s: v for s, v in by_suf.items() if len({pref[i] for i in v}) > 1}
    same_suf_same_text = sum(1 for v in cross_suf.values() if len({hashes[i] for i in v}) == 1)
    by_h = defaultdict(list)
    for i, h in enumerate(hashes):
        by_h[h].append(i)
    dup_h = {h: v for h, v in by_h.items() if len(v) > 1}
    cross_prefix_text = sum(1 for v in dup_h.values() if len({pref[i] for i in v}) > 1)
    cross_source_text = sum(1 for v in dup_h.values() if len({srcs[i] for i in v}) > 1)
    return {
        "articles": n, "unique_ids": len(set(ids)), "duplicate_id_rows": n - len(set(ids)),
        "prefix_counts": dict(Counter(pref)),
        "suffix_groups_spanning_prefixes": len(cross_suf),
        "rows_in_cross_prefix_suffix_groups": int(sum(len(v) for v in cross_suf.values())),
        "cross_prefix_suffix_groups_with_identical_text": same_suf_same_text,
        "exact_text_duplicate_groups": len(dup_h),
        "rows_in_exact_text_duplicate_groups": int(sum(len(v) for v in dup_h.values())),
        "exact_text_dup_groups_spanning_prefixes": cross_prefix_text,
        "exact_text_dup_groups_spanning_sources": cross_source_text,
    }
