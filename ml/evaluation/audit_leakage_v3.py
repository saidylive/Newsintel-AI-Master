#!/usr/bin/env python
"""v3 leakage audit for all five model datasets, original split vs. leakage-controlled v3 split.

Extends (does not edit) :mod:`ml.evaluation.audit_leakage`: the normalisation, shingling and
the cross-split near-duplicate search (``find_near_duplicates``) are imported from it, and the
report vocabulary is the same (PASS / FAIL / NOT_RUN / STRUCTURAL_RISK, plus NOT_APPLICABLE).
Both the original and the v3 split go through the *same* code path (``audit_view``).

    python -m ml.evaluation.audit_leakage_v3 --source-root R --private-dir P \\
        --out research_reports/preprint_v0.3/04_POST_REMEDIATION_LEAKAGE_AUDIT.json \\
        --stats-csv research_reports/preprint_v0.3/02_SPLIT_STATISTICS_BEFORE_AFTER.csv \\
        --manifest-dir research_reports/preprint_v0.3/manifests

Datasets: ``ner``, ``re``, ``evidence``, ``relevance``, ``event_type``.  Views: ``original``
(files as trained: NER/RE/evidence v2 files; relevance/event-type = lineage-A reconstruction of
``train_event_detector.py`` / ``train_event_classifier.py``, seed 13) and ``v3`` (materialized files
in ``--private-dir``).

Checks (per dataset where applicable): exact_text_duplicates, token_sequence_duplicates (NER),
near_duplicates, id_overlap, incident_cluster_overlap, sentence_overlap (RE/evidence), re_triple_overlap,
entity_pair_overlap (RE), external_partition_violations (NER WikiANN), conflicting_annotations,
cross_source_prefix_duplicates (articles), normalization_collisions, cross_task_article_overlap,
derived_from_test (vocabulary / label / threshold provenance).

The report contains counts, row indices and article ids only — never text.  ``leakage_free_claim``
is True only if every applicable check ran and PASSED; the provenance checks make this
deliberately unreachable until they can actually be run.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluation.audit_leakage import (FAIL, NOT_RUN, PASS, RISK, find_near_duplicates,
                                         normalize_text, shingles)

NA = "NOT_APPLICABLE"
SCHEMA_VERSION = 1
PARTS = ("train", "valid", "test")
BIT = {"train": 1, "valid": 2, "test": 4}
WIKIANN_EXPECTED = {"wikiann_train": "train", "wikiann_validation": "valid", "wikiann_test": "test"}
BN = re.compile("[\u0980-\u09FF]")
MAX_EX = 10


# --------------------------------------------------------------------------- helpers
def _res(status, summary, counts=None, examples=None, reason=None):
    return {"status": status, "summary": summary, "counts": counts or {}, "examples": examples or [],
            "reason": reason}


def _na(why):
    return _res(NA, why, reason=why)


def key_masks(keys_by_part: dict[str, list]) -> dict:
    """key -> bitmask of partitions it occurs in."""
    m: dict = defaultdict(int)
    for p, keys in keys_by_part.items():
        b = BIT[p]
        for k in keys:
            m[k] |= b
    return m


def cross_stats(keys_by_part: dict[str, list], masks: dict | None = None, row_filter=None) -> dict:
    """Rows of each partition whose key occurs in another partition (counts + rates)."""
    masks = masks or key_masks(keys_by_part)
    out = {}
    for p, keys in keys_by_part.items():
        n = len(keys)
        b = BIT[p]
        in_train = in_prior = in_other = 0
        for k in keys:
            mk = masks[k]
            in_other += bool(mk & ~b)
            if p != "train":
                in_train += bool(mk & BIT["train"])
                in_prior += bool(mk & (BIT["train"] | (BIT["valid"] if p == "test" else 0)))
        out[p] = {"rows": n, "rows_key_in_other_partition": in_other,
                  "rate_in_other_partition": round(in_other / n, 6) if n else None}
        if p != "train":
            out[p].update({"rows_key_in_train": in_train,
                           "rate_in_train": round(in_train / n, 6) if n else None,
                           "rows_key_in_earlier_partitions": in_prior,
                           "rate_in_earlier_partitions": round(in_prior / n, 6) if n else None})
    return out


def _status_from(stats: dict) -> str:
    return FAIL if any(v["rows_key_in_other_partition"] for v in stats.values()) else PASS


def _near(keys_by_part: dict[str, list], k: int, threshold: float, max_block: int = 2000):
    """Cross-partition near-duplicate (not exact) key pairs via the audit_leakage prefix filter."""
    nodes: dict[tuple, int] = {}
    node_list = []
    for p, keys in keys_by_part.items():
        for key in keys:
            if (key, p) not in nodes:
                nodes[(key, p)] = len(node_list)
                node_list.append((key, p))
    sets = [shingles(key, k) for key, _ in node_list]
    split_of = [p for _, p in node_list]
    pairs, st = find_near_duplicates(sets, split_of, threshold, max_block)
    pairs = [(i, j, jac) for i, j, jac in pairs if node_list[i][0] != node_list[j][0]]
    # rows of each partition with a near-dup (non-identical key) in another partition
    near_keys: dict[str, set] = defaultdict(set)
    near_in_train: dict[str, set] = defaultdict(set)
    pair_by_parts = Counter()
    for i, j, _ in pairs:
        (ka, pa), (kb, pb) = node_list[i], node_list[j]
        near_keys[pa].add(ka)
        near_keys[pb].add(kb)
        pair_by_parts["+".join(sorted((pa, pb), key=PARTS.index))] += 1
        if pb == "train":
            near_in_train[pa].add(ka)
        if pa == "train":
            near_in_train[pb].add(kb)
    rows = {}
    for p, keys in keys_by_part.items():
        n = len(keys)
        c = sum(1 for key in keys if key in near_keys[p])
        ct = sum(1 for key in keys if key in near_in_train[p]) if p != "train" else None
        rows[p] = {"rows": n, "rows_with_near_dup_in_other_partition": c,
                   "rate": round(c / n, 6) if n else None,
                   **({"rows_with_near_dup_in_train": ct, "rate_in_train": round(ct / n, 6) if n else None}
                      if p != "train" else {})}
    return pairs, st, rows, dict(pair_by_parts)


def _sample(seq, n=MAX_EX):
    return list(seq)[:n]


# --------------------------------------------------------------------------- per-kind accessors
def _lang_of(df, kind):
    if kind == "ner":
        return df["lang"].tolist()
    if kind == "re":
        return ["bn" if BN.search(t) else "en" for t in df["text"]]
    if kind == "evidence":
        return df["language"].tolist()
    return df["language"].fillna("unknown").tolist()


def view_keys(kind: str, parts: dict[str, pd.DataFrame]) -> dict:
    """Per-partition lists of keys used by the checks (private; never serialised)."""
    K: dict = {"norm": {}, "raw": {}, "label": {}}
    for p, df in parts.items():
        if kind == "ner":
            raw = [" ".join(map(str, t)) for t in df["tokens"]]
            K["tok"] = K.get("tok", {})
            K["tok"][p] = [tuple(map(str, t)) for t in df["tokens"]]
            K["label"][p] = [tuple(t) for t in df["tags"]]
        elif kind == "re":
            raw = df["text"].tolist()
            K["label"][p] = df["relation"].tolist()
        elif kind == "evidence":
            raw = df["sentence"].tolist()
            K["label"][p] = df["label"].tolist()
        else:
            raw = df["text"].tolist()
            K["label"][p] = df["combo"].tolist()
        K["raw"][p] = raw
        K["norm"][p] = [normalize_text(r) or "\x00raw:" + r for r in raw]
    return K


# --------------------------------------------------------------------------- the audit
def audit_view(kind: str, parts: dict[str, pd.DataFrame], *, art_ctx: dict | None = None,
               cross_task: dict | None = None, params: dict | None = None) -> dict:
    prm = {"near_threshold": 0.8, "shingle_k": 3 if kind == "ner" else 5, "max_block": 2000,
           "min_chars": 30, **(params or {})}
    K = view_keys(kind, parts)
    norm, raw, label = K["norm"], K["raw"], K["label"]
    checks: dict = {}
    sizes = {p: len(d) for p, d in parts.items()}

    # exact (normalised) duplicates ------------------------------------------------
    masks = key_masks(norm)
    st = cross_stats(norm, masks)
    extra = {}
    if kind == "evidence":
        long_ = {p: [len(k) >= prm["min_chars"] for k in norm[p]] for p in parts}
        extra = {p: {"rows_key_in_other_partition_len_ge_min_chars": sum(
            1 for k, l in zip(norm[p], long_[p]) if l and masks[k] & ~BIT[p])} for p in parts}
    ex = []
    for p in ("test", "valid"):
        ex += [i for i, k in enumerate(norm[p]) if masks[k] & BIT["train"]][:MAX_EX]
    name = "sentence_overlap" if kind in ("re", "evidence") else "exact_text_duplicates"
    checks[name] = _res(_status_from(st), f"rows whose normalised {'sentence' if kind != 'ner' else 'token sequence'}"
                        " occurs in another partition",
                        {"per_partition": st, **({"evidence_len_split": extra} if extra else {}),
                         "unique_keys": len(masks),
                         "unique_keys_in_multiple_partitions": sum(1 for v in masks.values() if bin(v).count("1") > 1)},
                        examples=ex[:MAX_EX])

    # NER token-sequence (raw, case-sensitive) -------------------------------------
    if kind == "ner":
        tmask = key_masks(K["tok"])
        tst = cross_stats(K["tok"], tmask)
        checks["token_sequence_duplicates"] = _res(
            _status_from(tst), "rows whose exact token sequence (raw tokens) occurs in another partition",
            {"per_partition": tst})
    else:
        checks["token_sequence_duplicates"] = _na("NER only")

    # near duplicates ---------------------------------------------------------------
    pairs, nst, nrows, pbp = _near(norm, prm["shingle_k"], prm["near_threshold"], prm["max_block"])
    if pairs:
        status = FAIL
    elif nst["blocks_skipped"]:
        status = NOT_RUN
    else:
        status = PASS
    checks["near_duplicates"] = _res(
        status, f"cross-partition near-duplicate (non-identical) pairs, {prm['shingle_k']}-shingle Jaccard >= {prm['near_threshold']}",
        {"pairs": len(pairs), "pairs_by_partitions": pbp, "per_partition": nrows, "search": nst,
         "shingle_k": prm["shingle_k"], "threshold": prm["near_threshold"]},
        reason="blocks skipped: result incomplete" if nst["blocks_skipped"] else None)

    # ids ---------------------------------------------------------------------------
    id_col = {"evidence": "document_id", "relevance": "article_id", "event_type": "article_id"}.get(kind)
    if id_col:
        im = key_masks({p: d[id_col].tolist() for p, d in parts.items()})
        ids = {p: set(d[id_col]) for p, d in parts.items()}
        over = {f"{a}&{b}": len(ids[a] & ids[b]) for i, a in enumerate(PARTS) for b in PARTS[i + 1:] if a in ids and b in ids}
        checks["id_overlap"] = _res(FAIL if any(over.values()) else PASS, f"{id_col} shared between partitions",
                                    {"shared_ids": over, "unique_ids": {p: len(v) for p, v in ids.items()}})
    else:
        checks["id_overlap"] = _res(RISK, "no document/article ids in this dataset: same-source-document leakage cannot be "
                                    "controlled or measured", reason="no id column")

    # incident clusters (articles) ----------------------------------------------------
    if kind in ("relevance", "event_type"):
        inc_parts: dict[str, set] = defaultdict(set)
        for p, d in parts.items():
            for a, incs in zip(d["article_id"], d["incidents"]):
                for key in incs:
                    inc_parts[key].add(p)
        multi = {k: v for k, v in inc_parts.items() if len(v) > 1}
        arts = defaultdict(int)
        for p, d in parts.items():
            for a, incs in zip(d["article_id"], d["incidents"]):
                if any(k in multi for k in incs):
                    arts[p] += 1
        checks["incident_cluster_overlap"] = _res(
            FAIL if multi else PASS, "stage-11 incident keys (type|subtype|geonames|date; resolved location + date only) "
            "present in >1 partition",
            {"incident_keys_total": len(inc_parts), "incident_keys_in_multiple_partitions": len(multi),
             "articles_in_shared_incidents": dict(arts),
             "articles_with_incident_key": {p: int(sum(1 for i in d["incidents"] if i)) for p, d in parts.items()}},
            reason="only events with resolved location and known date are linkable (stage-11 catch-all buckets excluded)")
    else:
        checks["incident_cluster_overlap"] = _na("articles only")

    # RE triples / entity pairs -----------------------------------------------------
    if kind == "re":
        nrm = normalize_text
        trip = {p: [(a, nrm(h), nrm(t)) for a, h, t in zip(norm[p], d["head_text"], d["tail_text"])] for p, d in parts.items()}
        tst = cross_stats(trip)
        checks["re_triple_overlap"] = _res(_status_from(tst), "identical (sentence, head, tail) in another partition",
                                           {"per_partition": tst})
        pair = {p: [(h, t) for _, h, t in v] for p, v in trip.items()}
        pst = cross_stats(pair)
        # label agreement of eval pairs seen in train
        lab_train: dict = defaultdict(set)
        for pr, r in zip(pair["train"], label["train"]):
            lab_train[pr].add(r)
        agree = {}
        for p in ("valid", "test"):
            seen = [(pr, r) for pr, r in zip(pair[p], label[p]) if pr in lab_train]
            agree[p] = {"rows_pair_seen_in_train": len(seen),
                        "rows_label_among_train_labels_of_pair": sum(1 for pr, r in seen if r in lab_train[pr])}
        any_ = any(v["rows_key_in_other_partition"] for v in pst.values())
        checks["entity_pair_overlap"] = _res(
            RISK if any_ else PASS, "(head, tail) surface pair also present in another partition (not removable by sentence "
            "grouping; reported as memorisation risk)", {"per_partition": pst, "label_agreement": agree})
    else:
        checks["re_triple_overlap"] = _na("RE only")
        checks["entity_pair_overlap"] = _na("RE only")

    # external partition violations (NER) -------------------------------------------
    if kind == "ner":
        viol = Counter()
        n_w = Counter()
        exs = []
        for p, d in parts.items():
            for i, s in zip(d.index, d["source"]):
                if s in WIKIANN_EXPECTED:
                    n_w[p] += 1
                    if WIKIANN_EXPECTED[s] != p:
                        viol[f"{s}_in_{p}"] += 1
                        if len(exs) < MAX_EX:
                            exs.append(int(i))
        checks["external_partition_violations"] = _res(
            FAIL if viol else PASS, "WikiANN rows whose source partition tag differs from the partition they sit in",
            {"violations": dict(viol), "wikiann_rows_per_partition": dict(n_w),
             "violating_rows": int(sum(viol.values()))}, examples=exs)
    elif kind in ("re", "evidence"):
        checks["external_partition_violations"] = _res(
            NOT_RUN, "public-source rows (DocRED / Re-DocRED / FEVER / HotpotQA) carry no original-partition tag",
            reason="original external partition not recorded in the data")
    else:
        checks["external_partition_violations"] = _na("no external dataset")

    # conflicting annotations --------------------------------------------------------
    if kind == "ner":
        ckey = K["tok"]
    elif kind == "re":
        ckey = {p: list(zip(norm[p], [normalize_text(h) for h in d["head_text"]],
                            [normalize_text(t) for t in d["tail_text"]])) for p, d in parts.items()}
    elif kind == "evidence":
        ckey = {p: list(zip(d["target_type"], d["target"], norm[p])) for p, d in parts.items()}
    else:
        ckey = norm
    labs: dict = defaultdict(set)
    where: dict = defaultdict(int)
    for p in parts:
        for k, l in zip(ckey[p], label[p]):
            labs[k].add(l)
            where[k] |= BIT[p]
    conf = [k for k, v in labs.items() if len(v) > 1]
    c_cross = sum(1 for k in conf if bin(where[k]).count("1") > 1)
    c_eval = sum(1 for k in conf if where[k] & (BIT["valid"] | BIT["test"]))
    checks["conflicting_annotations"] = _res(
        FAIL if c_cross else PASS, "identical key (tokens / sentence+pair / sentence+target / article text) with different labels; "
        "FAIL if such a key spans partitions (keys with conflicts only inside one partition are reported as label ambiguity)",
        {"conflicting_keys": len(conf), "keys_spanning_partitions": c_cross, "keys_touching_valid_or_test": c_eval,
         "keys_train_only": len(conf) - c_eval})

    # cross-source-prefix duplicates (articles) -------------------------------------
    if kind in ("relevance", "event_type"):
        suf_parts: dict[str, set] = defaultdict(set)
        suf_pref: dict[str, set] = defaultdict(set)
        for p, d in parts.items():
            for s, pre in zip(d["suffix"], d["prefix"]):
                if s:
                    suf_parts[s].add(p)
                    suf_pref[s].add(pre)
        multi_pref = {s for s, v in suf_pref.items() if len(v) > 1}
        cross = {s for s in multi_pref if len(suf_parts[s]) > 1}
        checks["cross_source_prefix_duplicates"] = _res(
            FAIL if cross else PASS, "same id suffix under different source prefixes, in different partitions",
            {"suffixes_with_multiple_prefixes": len(multi_pref), "of_which_in_multiple_partitions": len(cross)},
            examples=_sample(sorted(cross)))
    else:
        checks["cross_source_prefix_duplicates"] = _na("articles only")

    # normalisation collisions --------------------------------------------------------
    variants: dict = defaultdict(set)
    for p in parts:
        for k, r in zip(norm[p], raw[p]):
            variants[k].add(r)
    coll = [k for k, v in variants.items() if len(v) > 1 and bin(masks[k]).count("1") > 1]
    checks["normalization_collisions"] = _res(
        FAIL if coll else PASS, "distinct raw strings that collapse to one normalised key and occur in >1 partition "
        "(missed by raw-string dedup)", {"keys": len(coll)})

    # cross-task article overlap (end-to-end contamination) -------------------------
    if cross_task and kind in cross_task:
        checks["cross_task_article_overlap"] = _res(
            RISK if any(v for v in cross_task[kind].values()) else PASS,
            "articles that are TEST for this task but TRAIN (or valid) for another task's split: contaminates end-to-end "
            "evaluation, not the single-task score", {"overlaps": cross_task[kind]})
    else:
        checks["cross_task_article_overlap"] = _na("only computed for article-keyed tasks")

    # provenance of vocabulary / labels / thresholds --------------------------------
    checks["derived_from_test"] = _provenance(kind)

    status_counts = Counter(c["status"] for c in checks.values())
    overall = {
        "failing": sorted(k for k, c in checks.items() if c["status"] == FAIL),
        "structural_risks": sorted(k for k, c in checks.items() if c["status"] == RISK),
        "not_run": sorted(k for k, c in checks.items() if c["status"] == NOT_RUN),
        "status_counts": dict(status_counts),
    }
    overall["leakage_free_claim"] = not (overall["failing"] or overall["structural_risks"] or overall["not_run"])
    return {"splits": sizes, "params": prm, "checks": checks, "overall": overall}


def _provenance(kind: str) -> dict:
    if kind == "ner":
        return _res(NOT_RUN, "weak_dict gazetteer is a static hand-written constant (ml/preprocessing/prepare_ner_dataset.py "
                    "WEAK_DICTS), so it cannot be derived from test sentences (CODE INSPECTION, not data-verified); silver rows "
                    "come from LLM events but carry no article id, so overlap with article-level splits (relevance/event) and "
                    "with the Pass-2 events that produced them cannot be measured",
                    reason="no linkage between NER rows and source articles/events")
    if kind == "re":
        return _res(NOT_RUN, "silver RE pairs derive from LLM events without article ids; DocRED negatives are sampled from the "
                    "same passages as positives; no document id to verify the vocabulary/entity inventory is train-only",
                    reason="no document ids")
    if kind == "evidence":
        return _res(NOT_RUN, "target descriptions are static per-target strings; silver labels come from the teacher pipeline run "
                    "on the whole corpus (teacher saw test articles by construction; unavoidable for silver labels)",
                    reason="teacher labelling is not split-aware")
    return _res(NOT_RUN, "no v3 model has been trained: threshold selection on valid-only cannot be verified for v3 "
                "(original lineage A selected on the validation split by code inspection, "
                "ml/training/train_event_detector.py:254-275); silver labels were produced by teacher LLMs without split awareness; "
                "35% of Pass-1 labels have no logged provenance (v0.2 intake)", reason="no v3 retraining yet")


# --------------------------------------------------------------------------- loading
def _read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_row_view(root, kind, version, private_dir):
    from ml.data_splits import io as sio
    if version == "original":
        df = sio.load_rows(root, kind)
        return {p: df[df["orig_split"] == p].drop(columns=["orig_split"]) for p in PARTS}
    out = {}
    for p in PARTS:
        d = pd.DataFrame(_read_jsonl(Path(private_dir) / kind / f"{p}.jsonl"))
        out[p] = d
    return out


def article_views(root, private_dir, fr=None):
    """-> {'relevance': {version: parts}, 'event_type': {...}} sharing one frame."""
    from ml.data_splits.split_articles import lineage_a_event_type, lineage_a_relevance, load_article_frame
    if fr is None:
        fr, _ = load_article_frame(root)
    frx = fr.set_index("article_id", drop=False)
    rel_o = lineage_a_relevance(fr)
    ev_o, _kept = lineage_a_event_type(fr)
    views = {"relevance": {"original": {p: frx.loc[v] for p, v in rel_o.items()}},
             "event_type": {"original": {p: frx.loc[v] for p, v in ev_o.items()}}}
    for kind, d in (("relevance", "relevance"), ("event_type", "event_type")):
        parts = {}
        for p in PARTS:
            ids = [r["article_id"] for r in _read_jsonl(Path(private_dir) / d / f"{p}.jsonl")]
            parts[p] = frx.loc[ids]
        views[kind]["v3"] = parts
    return views, fr


def run_all(root, private_dir, datasets=None) -> tuple[dict, dict]:
    """Returns (report, views) where views hold the partition frames used (private)."""
    from ml.data_splits import io as sio
    kinds = datasets or ["ner", "re", "evidence", "relevance", "event_type"]
    views: dict = {k: {} for k in kinds}
    for k in ("ner", "re", "evidence"):
        if k in kinds:
            for v in ("original", "v3"):
                views[k][v] = load_row_view(root, k, v, private_dir)
    fr = None
    if "relevance" in kinds or "event_type" in kinds:
        av, fr = article_views(root, private_dir)
        for k in ("relevance", "event_type"):
            if k in kinds:
                views[k] = av[k]
    # cross-task: newsintel evidence documents vs relevance partitions
    cross: dict = {}
    if "evidence" in kinds and "relevance" in kinds:
        for v in ("original", "v3"):
            cross.setdefault("evidence", {})
            ev = views["evidence"][v]
            rel = views["relevance"][v]
            rel_ids = {p: set(rel[p]["article_id"]) for p in PARTS}
            res = {}
            for ep in ("valid", "test"):
                docs = set(ev[ep]["document_id"])
                for rp in ("train",) + (("valid",) if ep == "test" else ()):
                    res[f"evidence_{ep}_docs_in_relevance_{rp}"] = len(docs & rel_ids[rp])
            cross["evidence"][v] = res
            cross.setdefault("relevance", {})
            cross["relevance"][v] = {f"relevance_{ep}_articles_in_evidence_train_docs": len(
                rel_ids[ep] & set(ev["train"]["document_id"])) for ep in ("valid", "test")}
    report = {"schema_version": SCHEMA_VERSION, "tool": "ml.evaluation.audit_leakage_v3",
              "datasets": {}}
    for k in kinds:
        report["datasets"][k] = {}
        for v in ("original", "v3"):
            ct = None
            if cross and k in cross:
                ct = {k: cross[k][v]}
            report["datasets"][k][v] = audit_view(k, views[k][v], cross_task=ct)
    return report, views


# --------------------------------------------------------------------------- statistics
def partition_stats_rows(kind: str, version: str, parts: dict[str, pd.DataFrame], audit: dict, manifest: dict | None):
    rows = []

    def add(p, dim, key, val):
        rows.append({"dataset": kind, "version": version, "partition": p, "dimension": dim, "key": key, "value": val})

    chk = audit["checks"]
    ex = chk.get("sentence_overlap") or chk["exact_text_duplicates"]
    nd = chk["near_duplicates"]["counts"]["per_partition"]
    total_n = sum(len(d) for d in parts.values())
    for p, d in parts.items():
        n = len(d)
        add(p, "n", "rows", n)
        add(p, "n", "fraction_of_total", round(n / total_n, 6) if total_n else 0)
        langs = Counter(_lang_of(d, kind))
        for k, v in sorted(langs.items()):
            add(p, "language", k, v)
        if kind == "ner":
            for k, v in sorted(Counter(d["source"]).items()):
                add(p, "source", k, v)
            ent = Counter()
            sent = Counter()
            for tags in d["tags"]:
                ts = {t[2:] for t in tags if t.startswith("B-")}
                for t in tags:
                    if t.startswith("B-"):
                        ent[t[2:]] += 1
                for t in ts:
                    sent[t] += 1
            for k, v in sorted(ent.items()):
                add(p, "class_entity_mentions", k, v)
            for k, v in sorted(sent.items()):
                add(p, "class_sentences_with_type", k, v)
            add(p, "class_sentences_with_type", "NO_ENTITY", int(sum(1 for t in d["tags"] if not any(x.startswith("B-") for x in t))))
        elif kind == "re":
            for k, v in sorted(Counter(d["relation"]).items()):
                add(p, "class", k, v)
            for k, v in sorted(Counter(d["source"]).items()):
                add(p, "source", k, v)
            for k, v in sorted(Counter(zip(d["head_type"], d["tail_type"])).items()):
                add(p, "entity_type_pair", f"{k[0]}->{k[1]}", v)
            add(p, "n", "unique_sentences", int(d["text"].map(normalize_text).nunique()))
        elif kind == "evidence":
            for k, v in sorted(Counter(d["label"]).items()):
                add(p, "class", str(k), v)
            for k, v in sorted(Counter(d["source"]).items()):
                add(p, "source", k, v)
            for k, v in sorted(Counter(d["event_type"].replace("", "none")).items()):
                add(p, "event_type", k, v)
            add(p, "n", "documents", int(d["document_id"].nunique()))
        else:
            for k, v in sorted(Counter(d["relevant"]).items()):
                add(p, "class_relevant", str(k), v)
            for k, v in sorted(Counter(d["combo"]).items()):
                add(p, "class_combo", k, v)
            for f in ("has_accident", "has_disaster", "has_crime", "has_crop_report"):
                add(p, "class_positives", f, int(d[f].astype(bool).sum()))
            for k, v in sorted(Counter(d["source"].fillna("unknown")).items()):
                add(p, "source", k, v)
            for k, v in sorted(Counter(d["prefix"]).items()):
                add(p, "id_prefix", k, v)
        # duplicate stats
        e = ex["counts"]["per_partition"][p]
        add(p, "duplicates", "rows_key_in_other_partition", e["rows_key_in_other_partition"])
        add(p, "duplicates", "rate_key_in_other_partition", e["rate_in_other_partition"])
        if "rows_key_in_train" in e:
            add(p, "duplicates", "rows_key_in_train", e["rows_key_in_train"])
            add(p, "duplicates", "rate_key_in_train", e["rate_in_train"])
        add(p, "duplicates", "rows_near_dup_in_other_partition", nd[p]["rows_with_near_dup_in_other_partition"])
        if "rows_with_near_dup_in_train" in nd[p]:
            add(p, "duplicates", "rows_near_dup_in_train", nd[p]["rows_with_near_dup_in_train"])
    # groups
    if manifest:
        st = manifest["stats"]
        gk = {"relevance": "groups_per_partition_original_lineage_a_relevance"}.get(kind, "groups_per_partition_original")
        gk = gk if gk in st else None
        gsrc = (st.get(gk) if version == "original" and gk else st.get("groups_per_partition_v3")) if version != "original" or gk else None
        if kind == "event_type":
            gsrc = None          # manifest group counts are for the shared relevance partition, not the event-type subset
        if gsrc:
            for p in PARTS:
                add(p, "groups", "n_groups_in_partition", gsrc[p])
            add("all", "groups", "groups_in_more_than_one_partition", gsrc["groups_in_more_than_one_partition"])
        if version == "v3":
            for reason, dd in manifest["dropped"].items():
                add("all", "dropped", reason, dd["n"])
            add("all", "groups", "n_groups_total", st.get("groups", st.get("documents", "")))
    return rows


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "version", "partition", "dimension", "key", "value"])
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--private-dir", required=True, help="dir with materialized v3 splits (private)")
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-csv", default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    a = ap.parse_args(argv)
    report, views = run_all(a.source_root, a.private_dir, a.datasets)
    mans = {}
    if a.manifest_dir:
        for ds in ("ner", "re", "evidence", "articles"):
            mp = Path(a.manifest_dir) / f"{ds}_split_manifest.json"
            if mp.exists():
                mans[ds] = json.loads(mp.read_text(encoding="utf-8"))
    report["manifests_used"] = sorted(mans)
    report["residual_risks"] = RESIDUAL_RISKS
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
    if a.stats_csv:
        rows = []
        for k, vs in views.items():
            for v, parts in vs.items():
                man = mans.get({"relevance": "articles", "event_type": "articles"}.get(k, k))
                rows += partition_stats_rows(k, v, parts, report["datasets"][k][v], man)
        write_csv(rows, a.stats_csv)
    for k, vs in report["datasets"].items():
        for v, r in vs.items():
            print(k, v, r["overall"]["failing"], r["overall"]["structural_risks"], r["overall"]["not_run"])
    return 0


RESIDUAL_RISKS = [
    "RE: no document id; different sentences of the same DocRED passage / silver article may sit in different partitions; "
    "entity-pair and surface-form overlap remain (measured, not removed).",
    "NER: silver/weak rows carry no article id; overlap with article-level splits and teacher events is unmeasurable.",
    "NER: near-duplicate search on short token sequences (trigram Jaccard 0.8) is effectively exact-match; paraphrases and "
    "same-entity-different-context sentences are not detected.",
    "Evidence: sentences of different documents that are paraphrases below Jaccard 0.8 remain; FEVER/HotpotQA/Re-DocRED "
    "reuse is removed from valid/test by dropping, leaving very few FEVER rows in valid/test.",
    "Articles: incident grouping only links events with a resolved GeoNames id and a known date (1,783 + 48 events unlinked); "
    "stage-11 keys are a heuristic for 'same incident'; syndicated rewrites below Jaccard 0.8 are not grouped; "
    "temporal/source/language confounding is NOT removed (random grouped split, not a temporal split).",
    "Silver labels come from teacher LLMs that were not split-aware; test labels are teacher outputs, not human gold.",
    "Cross-task article overlap (evidence documents vs relevance/event splits) affects end-to-end evaluation.",
]

if __name__ == "__main__":
    sys.exit(main())
