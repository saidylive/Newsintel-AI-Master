#!/usr/bin/env python
"""Train/validation/test leakage audit for the distilled-classifier datasets.

Reconstructs the splits exactly as the repo code does (or reads an explicit
split manifest) and runs a fixed battery of checks. Nothing here needs a GPU,
torch, or a network; it is pandas + numpy + scikit-learn only.

    python -m ml.evaluation.audit_leakage --task relevance --out leak_relevance.json
    python -m ml.evaluation.audit_leakage --task evidence   --data path/to/task3.parquet \\
        --target-col target --out leak_evidence.json
    python -m ml.evaluation.audit_leakage --task event_type --split-manifest splits.json

Dataset layouts (``--data`` defaults to ``<root>/data/distill/...``):

* relevance  : ``text,label``                      split = ``train_test_split(0.2, rs=0, stratify=label)``
* event_type : ``article_id,text,has_accident,has_disaster,has_crime``
                                                   split = ``train_test_split(0.2, rs=0)``
* evidence   : ``article_id,sentence,label``       split = ``GroupShuffleSplit(0.2, rs=0)`` by article_id

``--scheme eval_bundles`` (default) reproduces ml/evaluation/eval_bundles.py and
ml/inference/calibrate_thresholds.py (2-way train/test). ``--scheme
training_lineage`` reproduces the 80/10/10 seed-13 splits in
ml/training/train_event_detector.py / train_event_classifier.py (relevance and
event_type only; the evidence lineage shuffles documents with the *global*
``random`` state, which cannot be replayed from the parquet, so supply a
manifest). ``--split-manifest`` overrides either.

Split manifest: JSON ``{"train": [row_pos, ...], "test": [...]}`` (row positions
into the dataframe) or a CSV with columns ``row,split`` or ``<id-col>,split``.

Report schema (``schema_version`` = 1; stable keys)::

    {
      "schema_version": 1, "tool": "ml.evaluation.audit_leakage",
      "task": str, "scheme": str, "synthetic": bool,
      "input": {"path": str|null, "rows": int, "columns": [...], "sha256": str|null},
      "params": {near_threshold, shingle_words, max_block, ...},
      "splits": {"<name>": {"rows": int, "groups": int|null}},
      "checks": {"<check_name>": {
            "status": "PASS"|"FAIL"|"NOT_RUN"|"STRUCTURAL_RISK",
            "summary": str, "counts": {...}, "examples": [...ids/hashes only...],
            "reason": str|None, "refs": [...file:line...]}},
      "overall": {"leakage_free_claim": bool, "failing": [...],
                  "structural_risks": [...], "not_run": [...]}
    }

Check statuses: PASS (ran, nothing found, run was complete), FAIL (leak found),
NOT_RUN (missing column / input, or the run was incomplete — ``reason`` says
which), STRUCTURAL_RISK (the code path makes leakage possible or unmeasured
regardless of what the data contains). ``leakage_free_claim`` is True only when
every check ran and PASSed; with the structural checks below that is
deliberately hard to reach. The report contains row positions, article ids and
12-hex-char hashes only — never article text.

Near-duplicates: word k-shingles (default k=5), exact Jaccard >= 0.8 (default).
Candidate generation is an LSH-free *prefix filter* (Chaudhuri et al. / PPJoin):
shingles are ordered rarest-first and each doc is indexed only by its first
``|A| - ceil(t|A|) + 1`` shingles, which guarantees every pair with Jaccard >= t
shares an indexed shingle. Candidates are verified with exact Jaccard, and only
cross-split pairs are verified. Blocks larger than ``max_block`` are skipped (and
counted); if any were skipped and nothing was found the check reports NOT_RUN
(incomplete) instead of PASS.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
import zlib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
PASS, FAIL, NOT_RUN, RISK = "PASS", "FAIL", "NOT_RUN", "STRUCTURAL_RISK"
EVENT_TYPES = ("accident", "disaster", "crime")
MAX_EXAMPLES = 10

DEFAULT_DATA = {
    "relevance": "data/distill/task1_relevance_dataset.parquet",
    "event_type": "data/distill/task2_eventtype_dataset.parquet",
    "evidence": "data/distill/task3_evidence_dataset.parquet",
}

# file:line references into the repo code the structural checks rest on.
REFS = {
    "relevance_split_calibrate": "ml/inference/calibrate_thresholds.py:111",
    "relevance_threshold_select": "ml/inference/calibrate_thresholds.py:119",
    "event_split_calibrate": "ml/inference/calibrate_thresholds.py:132",
    "event_threshold_select": "ml/inference/calibrate_thresholds.py:141",
    "relevance_split_eval": "ml/evaluation/eval_bundles.py:92",
    "relevance_thr_eval": "ml/evaluation/eval_bundles.py:99",
    "event_split_eval": "ml/evaluation/eval_bundles.py:115",
    "evidence_split_eval": "ml/evaluation/eval_bundles.py:156",
}

_PUNCT = re.compile(r"[^\w\u0980-\u09FF]+")
_ZW = re.compile("[\u200c\u200d]")


# --------------------------------------------------------------------------- #
# Normalisation / hashing / shingling
# --------------------------------------------------------------------------- #
def normalize_text(text) -> str:
    """NFKC + casefold + drop ZWJ/ZWNJ + punctuation->space + collapse spaces.

    The Bengali block (U+0980-09FF) is kept whole so vowel signs (category
    Mc/Mn, which ``\\w`` would drop) survive.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    s = _ZW.sub("", s)
    return " ".join(_PUNCT.sub(" ", s).split())


def text_hash(text) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()[:12]


def shingles(norm: str, k: int = 5) -> frozenset[int]:
    """Deterministic (crc32) hashed word k-shingles of an already-normalised text."""
    toks = norm.split()
    if not toks:
        return frozenset()
    if len(toks) < k:
        return frozenset({zlib.crc32(" ".join(toks).encode("utf-8"))})
    return frozenset(zlib.crc32(" ".join(toks[i:i + k]).encode("utf-8"))
                     for i in range(len(toks) - k + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def find_near_duplicates(sets: list[frozenset], split_of: list[str], threshold: float = 0.8,
                         max_block: int = 2000, min_shingles: int = 1):
    """Cross-split pairs with exact Jaccard >= threshold via a prefix filter.

    Returns ``(pairs, stats)``; ``pairs`` is a list of ``(i, j, jaccard)`` with
    ``split_of[i] != split_of[j]``. ``stats['blocks_skipped']`` > 0 means the
    result may be incomplete.
    """
    n = len(sets)
    df: Counter = Counter()
    for s in sets:
        df.update(s)
    postings: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        if len(s) < min_shingles:
            continue
        ordered = sorted(s, key=lambda h: (df[h], h))          # rarest first
        plen = len(ordered) - math.ceil(threshold * len(ordered)) + 1
        for h in ordered[:max(plen, 1)]:
            postings[h].append(i)
    seen: set[tuple[int, int]] = set()
    pairs = []
    skipped = 0
    verified = 0
    for members in postings.values():
        if len(members) < 2:
            continue
        if len(members) > max_block:
            skipped += 1
            continue
        by_split: dict[str, list[int]] = defaultdict(list)
        for m in members:
            by_split[split_of[m]].append(m)
        if len(by_split) < 2:
            continue
        names = sorted(by_split)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                for i in by_split[names[a]]:
                    for j in by_split[names[b]]:
                        key = (i, j) if i < j else (j, i)
                        if key in seen:
                            continue
                        seen.add(key)
                        # size filter: Jaccard >= t needs |A|/|B| in [t, 1/t]
                        la, lb = len(sets[i]), len(sets[j])
                        if min(la, lb) < threshold * max(la, lb):
                            continue
                        verified += 1
                        jac = jaccard(sets[i], sets[j])
                        if jac >= threshold:
                            pairs.append((key[0], key[1], round(jac, 4)))
    return pairs, {"docs": n, "blocks": len(postings), "blocks_skipped": skipped,
                   "pairs_verified": verified}


# --------------------------------------------------------------------------- #
# Split reconstruction
# --------------------------------------------------------------------------- #
def reconstruct_splits(task: str, df, scheme: str = "eval_bundles") -> dict[str, np.ndarray]:
    """Row-position arrays per split, replicating the repo's split code."""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    idx = np.arange(len(df))
    if scheme == "eval_bundles":
        if task == "relevance":
            y = df["label"].to_numpy().astype(int)
            tr, te = train_test_split(idx, test_size=0.2, random_state=0, stratify=y)
        elif task == "event_type":
            tr, te = train_test_split(idx, test_size=0.2, random_state=0)
        elif task == "evidence":
            y = df["label"].to_numpy().astype(int)
            tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                          .split(idx, y, df["article_id"].values))
        else:
            raise ValueError(f"unknown task {task!r}")
        return {"train": np.sort(tr), "test": np.sort(te)}
    if scheme == "training_lineage":
        seed = 13
        if task == "relevance":
            y = df["label"].to_numpy().astype(int)
            tr, tmp = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
            va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=y[tmp])
        elif task == "event_type":
            import pandas as pd
            Y = df[[f"has_{t}" for t in EVENT_TYPES]].to_numpy().astype(int)
            combo = ["".join(map(str, r)) for r in Y]
            counts = pd.Series(combo).value_counts()
            strat = [c if counts[c] >= 4 else "rare" for c in combo]
            tr, tmp = train_test_split(idx, test_size=0.2, random_state=seed, stratify=strat)
            st = [strat[i] for i in tmp]
            vc = pd.Series(st).value_counts()
            st = [c if vc[c] >= 2 else "rare" for c in st]
            va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=st)
        else:
            raise ValueError("training_lineage split for 'evidence' shuffles documents with the global "
                             "random state (prepare_evidence_dataset.py:528) and cannot be replayed; "
                             "pass --split-manifest")
        return {"train": np.sort(tr), "valid": np.sort(va), "test": np.sort(te)}
    raise ValueError(f"unknown scheme {scheme!r}")


def load_split_manifest(path, df, id_col: str | None = None) -> dict[str, np.ndarray]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text())
        return {k: np.asarray(sorted(int(i) for i in v), dtype=int) for k, v in raw.items()}
    import pandas as pd
    m = pd.read_csv(path)
    if "row" in m.columns:
        pos = m["row"].astype(int).to_numpy()
    else:
        key = id_col or next((c for c in m.columns if c != "split"), None)
        lookup = defaultdict(list)
        for p, v in enumerate(df[key].astype(str)):
            lookup[v].append(p)
        pos = np.array([p for v in m[key].astype(str) for p in lookup.get(v, [])], dtype=int)
        m = m.loc[m[key].astype(str).isin(lookup)].reset_index(drop=True)
        if len(pos) != len(m):       # ids with several rows: expand split labels
            m = m.loc[np.repeat(np.arange(len(m)), [len(lookup[v]) for v in m[key].astype(str)])]
    out: dict[str, list] = defaultdict(list)
    for p, s in zip(pos, m["split"].astype(str), strict=True):
        out[s].append(int(p))
    return {k: np.asarray(sorted(v), dtype=int) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def _res(status, summary, counts=None, examples=None, reason=None, refs=None):
    return {"status": status, "summary": summary, "counts": counts or {},
            "examples": (examples or [])[:MAX_EXAMPLES], "reason": reason, "refs": refs or []}


def _not_run(summary, reason):
    return _res(NOT_RUN, summary, reason=reason)


def _split_of(n: int, splits: dict[str, np.ndarray]) -> list[str | None]:
    out: list[str | None] = [None] * n
    for name, ix in splits.items():
        for i in ix:
            out[int(i)] = name
    return out


def _ids(df, id_col, pos):
    return {"row": int(pos), **({"id": str(df[id_col].iloc[pos])} if id_col else {})}


def check_exact_duplicates(df, text_col, id_col, split_of, hashes):
    by_hash: dict[str, list[int]] = defaultdict(list)
    for i, (h, s) in enumerate(zip(hashes, split_of, strict=True)):
        if s is not None and h != text_hash(""):
            by_hash[h].append(i)
    leaking = {h: m for h, m in by_hash.items() if len({split_of[i] for i in m}) > 1}
    rows_in = sum(len(m) for m in leaking.values())
    ex = [{"hash": h, "rows": [_ids(df, id_col, i) | {"split": split_of[i]} for i in m[:4]]}
          for h, m in list(leaking.items())[:MAX_EXAMPLES]]
    return _res(FAIL if leaking else PASS,
                f"{len(leaking)} normalized-text hash(es) occur in more than one split",
                {"hash_groups_across_splits": len(leaking), "rows_involved": rows_in,
                 "rows_checked": int(sum(len(m) for m in by_hash.values()))}, ex)


def check_near_duplicates(df, id_col, split_of, norm_texts, threshold, shingle_k, max_block,
                          unit="document"):
    pos = [i for i, s in enumerate(split_of) if s is not None]
    sets = [shingles(norm_texts[i], shingle_k) for i in pos]
    sp = [split_of[i] for i in pos]
    pairs, st = find_near_duplicates(sets, sp, threshold, max_block)
    cnt = {"pairs_cross_split": len(pairs), "docs_checked": len(pos), **st,
           "threshold": threshold, "shingle_words": shingle_k, "unit": unit}
    if pairs:
        ex = [{"a": _ids(df, id_col, pos[i]) | {"split": sp[i]},
               "b": _ids(df, id_col, pos[j]) | {"split": sp[j]}, "jaccard": jc}
              for i, j, jc in pairs[:MAX_EXAMPLES]]
        tests = {sp[j] if sp[i] == "train" else sp[i] for i, j, _ in pairs}
        cnt["docs_in_any_pair"] = len({x for i, j, _ in pairs for x in (i, j)})
        return _res(FAIL, f"{len(pairs)} cross-split near-duplicate pair(s) at Jaccard>={threshold}",
                    cnt, ex) | {"other_split_names": sorted(tests)}
    if st["blocks_skipped"]:
        return _res(NOT_RUN, "incomplete: oversized blocks skipped", cnt,
                    reason=f"{st['blocks_skipped']} block(s) larger than max_block={max_block} were skipped; "
                           "raise --max-block or shorten shingles")
    return _res(PASS, f"no cross-split pair at Jaccard>={threshold}", cnt)


def check_id_overlap(df, id_col, split_of, task):
    if not id_col or id_col not in df.columns:
        return _res(NOT_RUN, "no article_id column", reason=f"task {task!r} data has no id column; "
                    "row-level identity of articles cannot be checked")
    by_id: dict[str, set] = defaultdict(set)
    for i, s in enumerate(split_of):
        if s is not None:
            by_id[str(df[id_col].iloc[i])].add(s)
    leaking = [k for k, v in by_id.items() if len(v) > 1]
    return _res(FAIL if leaking else PASS,
                f"{len(leaking)} id(s) appear in >1 split", {"ids_checked": len(by_id),
                                                              "ids_across_splits": len(leaking)},
                [{"id": k, "splits": sorted(by_id[k])} for k in leaking])


def check_split_granularity(task, scheme, manifest_used):
    if manifest_used:
        return _res(NOT_RUN, "split came from a manifest", reason="granularity of an external manifest "
                    "cannot be inferred; check id_overlap / near_duplicates instead")
    if task in ("relevance", "event_type"):
        return _res(RISK, "split is ROW-level (train_test_split over row indices), not group-level: "
                    "same-article, same-event and syndicated rows can straddle train/test",
                    {"unit": "row"}, refs=[REFS["relevance_split_eval"] if task == "relevance"
                                           else REFS["event_split_eval"]])
    return _res(RISK, "split is group-level on article_id (GroupShuffleSplit) but groups are not "
                "deduplicated across articles: near-duplicate / syndicated articles under different "
                "article_ids can still straddle splits (see near_duplicates, run at article level)",
                {"unit": "article_id"}, refs=[REFS["evidence_split_eval"]])


def check_cluster_overlap(df, cluster_col, id_col, split_of):
    if not cluster_col:
        return _not_run("event/incident-cluster overlap", "no --cluster-col supplied (e.g. incident_id "
                        "from newsintel_staging/pipeline/cluster.py:240)")
    if cluster_col not in df.columns:
        return _not_run("event/incident-cluster overlap", f"column {cluster_col!r} not in data")
    by: dict[str, set] = defaultdict(set)
    rows: dict[str, int] = Counter()
    for i, s in enumerate(split_of):
        if s is not None and not _isnull(df[cluster_col].iloc[i]):
            k = str(df[cluster_col].iloc[i])
            by[k].add(s)
            rows[k] += 1
    leaking = [k for k, v in by.items() if len(v) > 1]
    return _res(FAIL if leaking else PASS, f"{len(leaking)} of {len(by)} clusters span >1 split",
                {"clusters": len(by), "clusters_across_splits": len(leaking),
                 "rows_in_leaking_clusters": int(sum(rows[k] for k in leaking))},
                [{"cluster": k, "splits": sorted(by[k])} for k in leaking])


def check_source_overlap(df, source_col, split_of):
    if not source_col:
        return _not_run("source/outlet leakage", "no --source-col supplied")
    if source_col not in df.columns:
        return _not_run("source/outlet leakage", f"column {source_col!r} not in data")
    by: dict[str, Counter] = defaultdict(Counter)
    for i, s in enumerate(split_of):
        if s is not None:
            by[s][str(df[source_col].iloc[i])] += 1
    train = set(by.get("train", {}))
    non_train = [s for s in by if s != "train"]
    shared_rows = total = 0
    for s in non_train:
        for src, c in by[s].items():
            total += c
            shared_rows += c if src in train else 0
    disjoint = total > 0 and shared_rows == 0
    cnt = {"sources_per_split": {s: len(v) for s, v in by.items()},
           "non_train_rows": total, "non_train_rows_with_source_seen_in_train": shared_rows}
    if disjoint:
        return _res(PASS, "non-train splits use sources unseen in train", cnt)
    return _res(RISK, "sources are shared across splits; generalisation to unseen outlets is not "
                "tested by this split (style/boilerplate cues can transfer)", cnt)


def _isnull(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def prompt_snippets(prompt_dir: Path, min_len: int = 30) -> list[tuple[str, str]]:
    """(file, snippet) for every string literal line >= min_len chars in the prompt modules."""
    out = []
    for p in sorted(Path(prompt_dir).glob("*.py")):
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for line in node.value.splitlines():
                    n = normalize_text(line)
                    if len(n) >= min_len:
                        out.append((p.name, n))
    return out


def check_prompt_overlap(df, id_col, split_of, norm_texts, prompt_dir, test_names=("test", "valid")):
    if not prompt_dir or not Path(prompt_dir).is_dir():
        return _not_run("annotation-prompt text vs eval texts", "prompt dir not found / not supplied")
    snips = prompt_snippets(Path(prompt_dir))
    if not snips:
        return _not_run("annotation-prompt text vs eval texts", "no prompt snippets extracted")
    hits = []
    for i, s in enumerate(split_of):
        if s in test_names:
            t = norm_texts[i]
            for fname, sn in snips:
                if sn in t:
                    hits.append((i, fname, hashlib.sha1(sn.encode()).hexdigest()[:12]))
                    break
    note = ("Pass-1/Pass-2 prompts in newsintel_staging/llm/prompts contain schema/instruction text and "
            "'e.g.' fragments but no embedded few-shot article examples (zero-shot); this check "
            "scans every >=30-char prompt literal line for containment in evaluation texts.")
    cnt = {"snippets_scanned": len(snips), "eval_rows_checked": sum(1 for s in split_of if s in test_names),
           "eval_rows_containing_prompt_text": len(hits)}
    if hits:
        return _res(FAIL, f"{len(hits)} eval row(s) contain prompt text", cnt,
                    [_ids(df, id_col, i) | {"prompt_file": f, "snippet_hash": h} for i, f, h in hits]) | {"note": note}
    return _res(PASS, "no prompt literal appears in eval texts", cnt) | {"note": note}


def check_threshold_tuning(task):
    if task == "relevance":
        return _res(RISK, "relevance threshold is selected on the same held-out 20% that eval_bundles later "
                    "reports at that threshold (calibrate_thresholds._best_threshold on the test rows); "
                    "reported F1 is therefore optimistically biased (selection on test)",
                    {"selected_on": "test_20pct", "reported_on": "test_20pct", "same_rows": True},
                    refs=[REFS["relevance_split_calibrate"], REFS["relevance_threshold_select"],
                          REFS["relevance_split_eval"], REFS["relevance_thr_eval"]])
    if task == "event_type":
        return _res(RISK, "per-label thresholds are selected on the same held-out 20% that eval_bundles "
                    "later reports (calibrate_thresholds per-label sweep on test rows)",
                    {"selected_on": "test_20pct", "reported_on": "test_20pct", "same_rows": True},
                    refs=[REFS["event_split_calibrate"], REFS["event_threshold_select"],
                          REFS["event_split_eval"]])
    return _res(PASS, "evidence is scored at a fixed 0.5 threshold; no threshold selection on test",
                {"selected_on": None, "reported_on": "test_20pct", "fixed_threshold": 0.5},
                refs=["ml/evaluation/eval_bundles.py:169"]) | {
        "note": "Structural only: confirm the checkpoint's own early-stopping/model-selection set."}


def check_sentence_duplicates_and_conflicts(df, id_col, text_col, label_col, target_col, split_of, hashes):
    """Same normalized text with different labels, within and across splits."""
    if label_col is None or label_col not in df.columns:
        return _not_run("conflicting labels", "no label column")
    lab = df[label_col].astype(str).to_numpy()
    out = {}
    for variant, key_fn in (("text_only", lambda i: hashes[i]),
                            ("text_and_target", (lambda i: hashes[i] + "|" + text_hash(df[target_col].iloc[i]))
                             if target_col and target_col in df.columns else None)):
        if key_fn is None:
            out[variant] = None
            continue
        groups: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(split_of):
            if s is not None:
                groups[key_fn(i)].append(i)
        conflict = {k: m for k, m in groups.items() if len({lab[i] for i in m}) > 1}
        cross = {k: m for k, m in conflict.items() if len({split_of[i] for i in m}) > 1}
        dup_cross = {k: m for k, m in groups.items() if len({split_of[i] for i in m}) > 1}
        out[variant] = {"groups": len(groups), "conflicting_label_groups": len(conflict),
                        "conflicting_across_splits": len(cross),
                        "duplicate_groups_across_splits": len(dup_cross),
                        "_ex": [(k, m) for k, m in list(conflict.items())[:MAX_EXAMPLES]]}
    primary = out["text_and_target"] or out["text_only"]
    ex = [{"hash": k.split("|")[0], "rows": [_ids(df, id_col, i) | {"split": split_of[i], "label": lab[i]}
                                             for i in m[:4]]} for k, m in primary["_ex"]]
    counts = {v: {k: x for k, x in d.items() if k != "_ex"} if d else None for v, d in out.items()}
    counts["primary_variant"] = "text_and_target" if out["text_and_target"] else "text_only"
    bad = primary["conflicting_label_groups"] > 0
    note = None
    if not out["text_and_target"]:
        note = ("no target column: for target-conditioned evidence data the same sentence can legitimately "
                "carry different labels under different targets; supply --target-col to separate those.")
    res = _res(FAIL if bad else PASS,
               f"{primary['conflicting_label_groups']} normalized text group(s) carry >1 label "
               f"({primary['conflicting_across_splits']} across splits)", counts, ex)
    if note:
        res["note"] = note
    return res


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def audit(df, task: str, *, scheme: str = "eval_bundles", splits: dict | None = None,
          cluster_col: str | None = None, source_col: str | None = None, target_col: str | None = None,
          prompt_dir=None, near_threshold: float = 0.8, shingle_words: int = 5, max_block: int = 2000,
          input_meta: dict | None = None, synthetic: bool = False) -> dict:
    """Run every check and return the JSON-serialisable report."""
    manifest_used = splits is not None
    if splits is None:
        splits = reconstruct_splits(task, df, scheme)
    id_col = "article_id" if "article_id" in df.columns else None
    text_col = "sentence" if task == "evidence" else "text"
    label_col = "label" if task in ("relevance", "evidence") else None
    if task == "event_type":
        # multi-label: collapse to a label-combo string for conflict detection
        df = df.copy()
        df["_label_combo"] = df[[f"has_{t}" for t in EVENT_TYPES]].astype(int).astype(str).agg("".join, axis=1)
        label_col = "_label_combo"
    n = len(df)
    split_of = _split_of(n, splits)
    norm = [normalize_text(t) for t in df[text_col]]
    hashes = [hashlib.sha1(t.encode("utf-8")).hexdigest()[:12] for t in norm]

    checks = {}
    checks["split_granularity"] = check_split_granularity(task, scheme, manifest_used)
    checks["exact_duplicates"] = check_exact_duplicates(df, text_col, id_col, split_of, hashes)
    # near-duplicates at ARTICLE level for evidence (sentences of one article joined)
    if task == "evidence":
        if id_col:
            art_text: dict[str, list[str]] = defaultdict(list)
            art_split: dict[str, str | None] = {}
            for i in range(n):
                k = str(df[id_col].iloc[i])
                art_text[k].append(norm[i])
                art_split.setdefault(k, split_of[i])
            keys = list(art_text)
            adf = {"article_id": keys}
            import pandas as pd
            adf = pd.DataFrame(adf)
            checks["near_duplicates"] = check_near_duplicates(
                adf, "article_id", [art_split[k] for k in keys], [" ".join(art_text[k]) for k in keys],
                near_threshold, shingle_words, max_block, unit="article (sentences joined)")
        else:
            checks["near_duplicates"] = _not_run("near-duplicate articles", "no article_id to join sentences")
    else:
        checks["near_duplicates"] = check_near_duplicates(df, id_col, split_of, norm, near_threshold,
                                                          shingle_words, max_block, unit="row text")
    checks["id_overlap"] = check_id_overlap(df, id_col, split_of, task)
    checks["cluster_overlap"] = check_cluster_overlap(df, cluster_col, id_col, split_of)
    checks["source_overlap"] = check_source_overlap(df, source_col, split_of)
    checks["prompt_example_overlap"] = check_prompt_overlap(df, id_col, split_of, norm, prompt_dir)
    checks["threshold_tuning_on_reported_rows"] = check_threshold_tuning(task)
    checks["duplicate_text_label_conflicts"] = check_sentence_duplicates_and_conflicts(
        df, id_col, text_col, label_col, target_col, split_of, hashes)

    failing = [k for k, v in checks.items() if v["status"] == FAIL]
    risks = [k for k, v in checks.items() if v["status"] == RISK]
    not_run = [k for k, v in checks.items() if v["status"] == NOT_RUN]
    return {
        "schema_version": SCHEMA_VERSION, "tool": "ml.evaluation.audit_leakage",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": task, "scheme": "manifest" if manifest_used else scheme, "synthetic": bool(synthetic),
        "input": {"rows": int(n), "columns": [c for c in df.columns if not c.startswith("_")],
                  **(input_meta or {})},
        "params": {"near_threshold": near_threshold, "shingle_words": shingle_words, "max_block": max_block,
                   "normalization": "NFKC+casefold+strip ZW+punct->space (Bengali block kept)",
                   "hash": "sha1(normalized)[:12]", "cluster_col": cluster_col, "source_col": source_col,
                   "target_col": target_col},
        "splits": {k: {"rows": int(len(v)),
                       "groups": (int(df[id_col].iloc[v].nunique()) if id_col else None)}
                   for k, v in splits.items()},
        "checks": checks,
        "overall": {"leakage_free_claim": not (failing or risks or not_run), "failing": failing,
                    "structural_risks": risks, "not_run": not_run,
                    "statement": ("No leakage-free claim is supported: see failing / structural_risks / "
                                  "not_run." if (failing or risks or not_run)
                                  else "All checks ran and passed.")},
    }


def _read_table(path: Path):
    import pandas as pd
    s = path.suffix.lower()
    if s == ".parquet":
        return pd.read_parquet(path)
    if s in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def _root() -> Path:
    env = os.environ.get("NEWSINTEL_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "newsintel_staging").is_dir():
            return parent
    return here.parents[2]


def main(argv=None) -> int:
    root = _root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(DEFAULT_DATA))
    ap.add_argument("--data", type=Path, default=None, help="parquet/csv/jsonl (default: data/distill/...)")
    ap.add_argument("--scheme", default="eval_bundles", choices=["eval_bundles", "training_lineage"])
    ap.add_argument("--split-manifest", type=Path, default=None)
    ap.add_argument("--cluster-col", default=None)
    ap.add_argument("--source-col", default=None)
    ap.add_argument("--target-col", default=None, help="evidence target column (separates legit "
                    "per-target label differences from true conflicts)")
    ap.add_argument("--prompt-dir", type=Path, default=root / "newsintel_staging" / "llm" / "prompts")
    ap.add_argument("--near-threshold", type=float, default=0.8)
    ap.add_argument("--shingle-words", type=int, default=5)
    ap.add_argument("--max-block", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None, help="write JSON here (default: stdout)")
    a = ap.parse_args(argv)

    path = a.data or (root / DEFAULT_DATA[a.task])
    if not path.is_file():
        print(f"data not found: {path}", file=sys.stderr)
        return 2
    df = _read_table(path)
    splits = load_split_manifest(a.split_manifest, df, "article_id") if a.split_manifest else None
    meta = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    rep = audit(df, a.task, scheme=a.scheme, splits=splits, cluster_col=a.cluster_col,
                source_col=a.source_col, target_col=a.target_col, prompt_dir=a.prompt_dir,
                near_threshold=a.near_threshold, shingle_words=a.shingle_words,
                max_block=a.max_block, input_meta=meta)
    text = json.dumps(rep, indent=2, ensure_ascii=False, default=str) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
        print(f"wrote {a.out}: failing={rep['overall']['failing']} risks={rep['overall']['structural_risks']} "
              f"not_run={rep['overall']['not_run']}")
    else:
        sys.stdout.write(text)
    return 1 if rep["overall"]["failing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
