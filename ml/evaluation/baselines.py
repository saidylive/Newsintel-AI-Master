#!/usr/bin/env python
"""Reproducible, GPU-free baselines and ablations for the NewsIntel classifiers.

Everything here is pure numpy / scikit-learn and every function reports explicit
numerators and denominators (a *ratio* is ``{"num": int, "den": int, "value":
float|None}``; ``value`` is None when ``den == 0``). All randomness is seeded
(default 0). Bootstrap CIs are percentile intervals over rows, or over groups
(articles) when ``groups`` is given.

Components
----------
1. ``RuleBasedDetector``   event detection from the repo's prefilter keywords
   (``newsintel_staging/pipeline/prefilter.py`` KEYWORD_REGEXES + _BN).
   Score = total regex hit count; relevance = any of the four types hit.
2. ``BM25`` + ``evaluate_evidence_retrieval``  lexical sentence retrieval
   (Okapi BM25, Lucene idf ``ln(1 + (N-n+0.5)/(n+0.5))``, k1=1.5, b=0.75),
   ranked within each (article, query) unit; Hit@k / P@k / R@k / MRR.
3. ``fit_evidence_classifiers``  TF-IDF + logistic regression on the sentence
   alone (*unconditioned*) vs the sentence plus its target (*conditioned*:
   type x word crossed features, target/sentence lexical overlap, BM25 score),
   trained and scored on the **same** split (default
   ``GroupShuffleSplit(0.2, random_state=0)`` by article id, as eval_bundles).
4. Oracle harness (``run_oracle_ablation``): feed gold evidence / gold entities
   into a downstream extractor to bound end-to-end error. Interface below.
5. Confidence / abstention: ``threshold_sweep`` (coverage vs precision/recall/F1),
   ``risk_coverage`` + ``aurc`` (risk-coverage area), ``abstention_band_sweep``.
6. Language slices: ``detect_language`` (Bengali-script share) and
   ``metrics_by_language``.

Oracle interface
----------------
``OracleExample(id, sentences, gold_evidence, gold_entities, gold_relations)``;
``selector(example) -> list[int]`` (sentence indices);
``extractor(example, evidence_sentences, gold_entities) -> {"entities": set,
"relations": set}`` where ``gold_entities`` is ``None`` (extractor predicts its
own entities) or a set (extractor MUST use these instead of predicting; this
is the "oracle entities" feed into relation extraction). Conditions:
``predicted`` (selector, own entities), ``oracle_evidence`` (gold sentences),
``oracle_entities`` (selector, gold entities), ``oracle_evidence_entities``.
``headroom`` = oracle F1 - predicted F1 attributes the end-to-end gap.

CLI::

    python -m ml.evaluation.baselines rule-detector --data d.parquet --label-col label
    python -m ml.evaluation.baselines bm25-evidence --data ev.parquet --query-col target
    python -m ml.evaluation.baselines evidence-classifiers --data ev.parquet --target-col target
    python -m ml.evaluation.baselines sweep --data scores.csv --score-col p --label-col y
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ml.evaluation.audit_leakage import normalize_text

SEED = 0
EVENT_TYPES = ("accident", "disaster", "crime")
ALL_RULE_TYPES = ("accident", "disaster", "crop_report", "crime")


# --------------------------------------------------------------------------- #
# Ratios, PRF, bootstrap, language
# --------------------------------------------------------------------------- #
def ratio(num, den) -> dict:
    return {"num": float(num) if isinstance(num, float) else int(num),
            "den": float(den) if isinstance(den, float) else int(den),
            "value": (float(num) / float(den)) if den else None}


def prf_counts(pred, truth) -> dict:
    """Binary PRF with explicit counts. F1 = 2tp / (2tp + fp + fn)."""
    pred = np.asarray(pred).astype(bool)
    truth = np.asarray(truth).astype(bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": int(len(truth)),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "accuracy": ratio(tp + tn, len(truth)),
            "positives": int(truth.sum())}


def bootstrap_ci(stat_fn: Callable[[np.ndarray], float], n: int, *, n_boot: int = 1000,
                 seed: int = SEED, groups=None, alpha: float = 0.05) -> dict:
    """Percentile bootstrap of ``stat_fn(row_indices)``; resamples groups if given."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n))
    if n == 0:
        return {"point": point, "lo": None, "hi": None, "n_boot": 0, "seed": seed}
    if groups is not None:
        g = np.asarray(groups)
        uniq, inv = np.unique(g, return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    vals = []
    for _ in range(n_boot):
        if groups is not None:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[k] for k in pick])
        else:
            idx = rng.integers(0, n, n)
        v = stat_fn(idx)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return {"point": point, "lo": None, "hi": None, "n_boot": 0, "seed": seed}
    return {"point": point, "lo": float(np.percentile(vals, 100 * alpha / 2)),
            "hi": float(np.percentile(vals, 100 * (1 - alpha / 2))), "n_boot": len(vals),
            "seed": seed, "level": 1 - alpha, "resampled": "groups" if groups is not None else "rows"}


def f1_stat(pred, truth) -> Callable[[np.ndarray], float | None]:
    pred = np.asarray(pred).astype(bool)
    truth = np.asarray(truth).astype(bool)

    def fn(idx):
        p, t = pred[idx], truth[idx]
        tp = int((p & t).sum())
        d = 2 * tp + int((p & ~t).sum()) + int((~p & t).sum())
        return (2 * tp / d) if d else None
    return fn


def detect_language(text) -> str:
    """'bn' if >= 50% of letters are in the Bengali block, 'en' if Latin, else 'other'/'unk'."""
    if not isinstance(text, str):
        return "unk"
    bn = sum(1 for c in text if "\u0980" <= c <= "\u09ff" and c.isalpha())
    la = sum(1 for c in text if c.isascii() and c.isalpha())
    tot = bn + la
    if tot == 0:
        return "unk"
    return "bn" if bn / tot >= 0.5 else "en"


def metrics_by_language(langs: Sequence[str], metric_fn: Callable[[np.ndarray], dict]) -> dict:
    """Apply ``metric_fn(indices)`` per language slice (plus 'all')."""
    langs = np.asarray(list(langs))
    out = {"all": metric_fn(np.arange(len(langs)))}
    for lg in sorted(set(langs.tolist())):
        out[lg] = metric_fn(np.flatnonzero(langs == lg))
    return out


# --------------------------------------------------------------------------- #
# 1. Rule-based event detector
# --------------------------------------------------------------------------- #
class RuleBasedDetector:
    """Keyword-hit detector over the repo's prefilter regexes (EN + BN)."""

    def __init__(self, types: Sequence[str] = ALL_RULE_TYPES):
        from newsintel_staging.pipeline import prefilter as pf
        self.types = tuple(types)
        self._en = pf.KEYWORD_REGEXES
        self._bn = pf.KEYWORD_REGEXES_BN

    def hit_counts(self, text: str) -> dict[str, int]:
        if not isinstance(text, str):
            return dict.fromkeys(self.types, 0)
        return {t: sum(1 for _ in self._en[t].finditer(text)) + sum(1 for _ in self._bn[t].finditer(text))
                if t in self._en and t in self._bn else 0 for t in self.types}

    def score_frame(self, texts) -> dict[str, np.ndarray]:
        rows = [self.hit_counts(t) for t in texts]
        out = {t: np.array([r[t] for r in rows], dtype=int) for t in self.types}
        out["any"] = np.sum([out[t] for t in self.types], axis=0) if rows else np.zeros(0, dtype=int)
        return out


def evaluate_rule_detector(texts, *, relevance=None, type_labels: dict | None = None, langs=None,
                           n_boot: int = 1000, seed: int = SEED) -> dict:
    """Score the rule detector. ``relevance``: 0/1 array; ``type_labels``: {type: 0/1 array}."""
    det = RuleBasedDetector()
    sc = det.score_frame(list(texts))
    langs = list(langs) if langs is not None else [detect_language(t) for t in texts]
    res: dict = {"detector": "prefilter_keywords_en_bn", "n": len(langs), "seed": seed,
                 "rule": "predict positive iff regex hit count >= 1"}

    def block(pred, truth):
        def one(ix):
            return prf_counts(pred[ix], truth[ix])
        d = metrics_by_language(langs, one)
        d["f1_ci"] = bootstrap_ci(f1_stat(pred, truth), len(truth), n_boot=n_boot, seed=seed)
        return d

    if relevance is not None:
        res["relevance"] = block(sc["any"] >= 1, np.asarray(relevance).astype(int))
        res["relevance"]["score_for_sweeps"] = "any_hit_count"
    if type_labels:
        res["per_type"] = {t: block(sc[t] >= 1, np.asarray(y).astype(int)) for t, y in type_labels.items()
                           if t in sc}
    res["_scores"] = {k: v.tolist() for k, v in sc.items()}
    return res


# --------------------------------------------------------------------------- #
# 2. BM25 + evidence retrieval
# --------------------------------------------------------------------------- #
def tokenize(text) -> list[str]:
    return normalize_text(text).split()


class BM25:
    """Okapi BM25 with Lucene-style idf. ``score(query, i)`` is a single document's score."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(corpus)
        self.tf = [defaultdict(int) for _ in corpus]
        self.dl = np.array([len(d) for d in corpus], dtype=float)
        self.avgdl = float(self.dl.mean()) if self.N else 0.0
        self.df: dict[str, int] = defaultdict(int)
        for i, d in enumerate(corpus):
            for t in d:
                self.tf[i][t] += 1
            for t in self.tf[i]:
                self.df[t] += 1

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1.0 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query: Sequence[str], i: int) -> float:
        s = 0.0
        norm = self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl) if self.avgdl else self.k1
        for t in query:                       # repeated query terms count repeatedly (standard)
            f = self.tf[i].get(t, 0)
            if f:
                s += self.idf(t) * f * (self.k1 + 1) / (f + norm)
        return s

    def scores(self, query: Sequence[str]) -> np.ndarray:
        return np.array([self.score(query, i) for i in range(self.N)])


def rank_units(units: Sequence[tuple[np.ndarray, np.ndarray]], ks=(1, 3, 5), *, n_boot=1000,
               seed=SEED, groups=None) -> dict:
    """Ranking metrics over units of ``(scores, gold_flags)`` (one unit = one article/target).

    Units with no gold sentence are excluded and counted. Ties are broken by
    original order (stable sort). Hit@k = any gold in top-k; P@k and R@k are
    micro-averaged (sum of golds in top-k over k*units / total golds); MRR is the
    mean reciprocal rank of the first gold.
    """
    kept = [(np.asarray(s, float), np.asarray(g).astype(int)) for s, g in units if np.sum(g) > 0]
    skipped = len(units) - len(kept)
    orders = [np.argsort(-s, kind="stable") for s, _ in kept]
    ranked = [g[o] for (_, g), o in zip(kept, orders, strict=True)]
    res: dict = {"units": len(kept), "units_without_gold": skipped, "ties": "stable (original order)"}
    for k in ks:
        hit = np.array([r[:k].any() for r in ranked], dtype=int)
        topk = np.array([r[:k].sum() for r in ranked])
        denom_p = np.array([min(k, len(r)) for r in ranked])
        gold = np.array([r.sum() for r in ranked])
        res[f"hit@{k}"] = ratio(int(hit.sum()), len(ranked)) | {
            "ci": bootstrap_ci(lambda ix, h=hit: float(h[ix].mean()) if len(ix) else None, len(hit),
                               n_boot=n_boot, seed=seed, groups=groups)}
        res[f"precision@{k}"] = ratio(int(topk.sum()), int(denom_p.sum()))
        res[f"recall@{k}"] = ratio(int(topk.sum()), int(gold.sum()))
    rr = np.array([1.0 / (int(np.argmax(r)) + 1) for r in ranked])
    res["mrr"] = ratio(float(rr.sum()), len(ranked)) | {
        "ci": bootstrap_ci(lambda ix: float(rr[ix].mean()) if len(ix) else None, len(rr),
                           n_boot=n_boot, seed=seed, groups=groups)}
    return res


def _units(df, group_col, query_col, label_col):
    keys = list(zip(df[group_col].astype(str), df[query_col].astype(str), strict=True)) if query_col \
        else [(a, "") for a in df[group_col].astype(str)]
    by: dict[tuple, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        by[k].append(i)
    return by


def evaluate_evidence_retrieval(df, *, group_col="article_id", query_col="target",
                                sentence_col="sentence", label_col="label", ks=(1, 3, 5),
                                n_boot=1000, seed=SEED, include_random=True) -> dict:
    """BM25 (query = target text) vs a seeded random ranker, within each (article, target) unit."""
    toks = [tokenize(s) for s in df[sentence_col]]
    bm = BM25(toks)
    y = df[label_col].to_numpy().astype(int)
    by = _units(df, group_col, query_col, label_col)
    rng = np.random.default_rng(seed)
    u_bm, u_rand, groups = [], [], []
    for (art, _q), ix in by.items():
        q = tokenize(df[query_col].iloc[ix[0]]) if query_col else []
        u_bm.append((np.array([bm.score(q, i) for i in ix]), y[ix]))
        u_rand.append((rng.random(len(ix)), y[ix]))
        groups.append(art)
    # drop groups of units without gold consistently with rank_units
    keep = [k for k, (_, g) in enumerate(u_bm) if g.sum() > 0]
    gk = np.array(groups)[keep] if keep else None
    out = {"method": "bm25(k1=1.5,b=0.75,lucene-idf)", "query": query_col, "idf_corpus": "all sentences in df",
           "bm25": rank_units(u_bm, ks, n_boot=n_boot, seed=seed, groups=gk)}
    if include_random:
        out["random"] = rank_units(u_rand, ks, n_boot=n_boot, seed=seed, groups=gk)
    return out


# --------------------------------------------------------------------------- #
# 3. Unconditioned vs target-conditioned evidence classifier
# --------------------------------------------------------------------------- #
def default_group_split(groups, labels=None, seed: int = SEED):
    from sklearn.model_selection import GroupShuffleSplit
    n = len(groups)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                  .split(np.arange(n), labels if labels is not None else np.zeros(n), np.asarray(groups)))
    return tr, te


def _overlap_features(sent_toks, tgt_toks, bm25_score):
    s, t = set(sent_toks), set(tgt_toks)
    inter = len(s & t)
    return [inter / len(t) if t else 0.0, inter / len(s | t) if (s | t) else 0.0,
            float(bool(t) and " ".join(tgt_toks) in " ".join(sent_toks)), bm25_score]


def fit_evidence_classifiers(df, *, train_idx=None, test_idx=None, sentence_col="sentence",
                             label_col="label", group_col="article_id", target_col="target",
                             target_type_col="target_type", seed=SEED, n_boot=500, threshold=0.5, C=1.0):
    """Fit both variants on identical splits and compare.

    The decision threshold is fixed (default 0.5), never tuned on the test rows.
    Returns per-variant metrics (with counts), AP/ROC-AUC, and a paired grouped
    bootstrap of the conditioned-minus-unconditioned difference.
    """
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = df[label_col].to_numpy().astype(int)
    groups = df[group_col].astype(str).to_numpy() if group_col in df.columns else np.arange(len(df)).astype(str)
    if train_idx is None or test_idx is None:
        train_idx, test_idx = default_group_split(groups, y, seed)
    train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
    sent = [normalize_text(s) for s in df[sentence_col]]
    split_info = {"train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
                  "train_pos": int(y[train_idx].sum()), "test_pos": int(y[test_idx].sum()),
                  "group_overlap": int(len(set(groups[train_idx]) & set(groups[test_idx]))),
                  "same_split_for_both_variants": True}

    vec = TfidfVectorizer(preprocessor=None, tokenizer=str.split, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), sublinear_tf=True)
    Xs_tr = vec.fit_transform([sent[i] for i in train_idx])
    Xs_te = vec.transform([sent[i] for i in test_idx])

    def lr():
        return LogisticRegression(max_iter=2000, random_state=seed, **({} if C == 1.0 else {"C": C}))

    results: dict = {"split": split_info, "threshold": threshold, "seed": seed, "variants": {}}
    probs: dict[str, np.ndarray] = {}
    m = lr().fit(Xs_tr, y[train_idx])
    probs["unconditioned"] = m.predict_proba(Xs_te)[:, 1]

    if target_col in df.columns:
        tgt = [tokenize(t) for t in df[target_col]]
        ttype = (df[target_type_col].astype(str).to_numpy() if target_type_col in df.columns
                 else np.array(["_"] * len(df)))
        stoks = [s.split() for s in sent]
        bm = BM25([stoks[i] for i in train_idx])            # idf from TRAIN sentences only
        cross_vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True)

        def numeric(ix):
            return np.array([_overlap_features(stoks[i], tgt[i], _bm25_pair(bm, stoks[i], tgt[i]))
                             for i in ix], dtype=float)

        def cross_docs(ix):
            return [" ".join(f"{ttype[i]}|{w}" for w in stoks[i]) for i in ix]

        Nu_tr, Nu_te = numeric(train_idx), numeric(test_idx)
        scale = np.maximum(Nu_tr.max(axis=0), 1e-9)
        Xc_tr = cross_vec.fit_transform(cross_docs(train_idx))
        Xc_te = cross_vec.transform(cross_docs(test_idx))
        Xt_tr = sp.hstack([Xs_tr, Xc_tr, sp.csr_matrix(Nu_tr / scale)]).tocsr()
        Xt_te = sp.hstack([Xs_te, Xc_te, sp.csr_matrix(Nu_te / scale)]).tocsr()
        probs["target_conditioned"] = lr().fit(Xt_tr, y[train_idx]).predict_proba(Xt_te)[:, 1]
    else:
        results["variants"]["target_conditioned"] = {
            "status": "NOT_RUN", "reason": f"column {target_col!r} missing; cannot condition on a target"}

    yt = y[test_idx]
    gt = groups[test_idx]
    for name, p in probs.items():
        pred = p >= threshold
        v = {"status": "OK", **prf_counts(pred, yt)}
        v["f1_ci"] = bootstrap_ci(f1_stat(pred, yt), len(yt), n_boot=n_boot, seed=seed, groups=gt)
        if 0 < yt.sum() < len(yt):
            v["average_precision"] = float(average_precision_score(yt, p))
            v["roc_auc"] = float(roc_auc_score(yt, p))
        results["variants"][name] = v
    if len(probs) == 2:
        pa, pb = probs["unconditioned"] >= threshold, probs["target_conditioned"] >= threshold
        fa, fb = f1_stat(pa, yt), f1_stat(pb, yt)
        results["paired_f1_diff_conditioned_minus_unconditioned"] = bootstrap_ci(
            lambda ix: (fb(ix) - fa(ix)) if fa(ix) is not None and fb(ix) is not None else None,
            len(yt), n_boot=n_boot, seed=seed, groups=gt)
    results["_test_scores"] = {k: v.tolist() for k, v in probs.items()}
    results["_test_idx"] = test_idx.tolist()
    return results


def _bm25_pair(bm: BM25, sent_toks, tgt_toks) -> float:
    """BM25 score of a (target-as-query, sentence-as-doc) pair under an index built elsewhere."""
    dl = len(sent_toks)
    norm = bm.k1 * (1 - bm.b + bm.b * dl / bm.avgdl) if bm.avgdl else bm.k1
    tf: dict[str, int] = defaultdict(int)
    for t in sent_toks:
        tf[t] += 1
    return sum(bm.idf(t) * tf[t] * (bm.k1 + 1) / (tf[t] + norm) for t in tgt_toks if tf.get(t))


# --------------------------------------------------------------------------- #
# 4. Oracle harness
# --------------------------------------------------------------------------- #
@dataclass
class OracleExample:
    id: str
    sentences: list[str]
    gold_evidence: list[int]
    gold_entities: set = field(default_factory=set)
    gold_relations: set = field(default_factory=set)


CONDITIONS = ("predicted", "oracle_evidence", "oracle_entities", "oracle_evidence_entities")


def _set_counts(pred: set, gold: set) -> tuple[int, int, int]:
    return len(pred & gold), len(pred - gold), len(gold - pred)


def _agg(counts: np.ndarray) -> dict:
    tp, fp, fn = (int(counts[:, i].sum()) for i in range(3))
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def run_oracle_ablation(examples: Sequence[OracleExample], selector, extractor, *, n_boot=500,
                        seed=SEED) -> dict:
    """Run the four conditions and report micro entity/relation PRF + headroom (see module docstring)."""
    ent = {c: [] for c in CONDITIONS}
    rel = {c: [] for c in CONDITIONS}
    ev = []
    for ex in examples:
        sel = sorted(set(selector(ex)))
        gold = sorted(set(ex.gold_evidence))
        ev.append(_set_counts(set(sel), set(gold)))
        for c in CONDITIONS:
            idx = gold if "oracle_evidence" in c else sel
            ents = ex.gold_entities if c in ("oracle_entities", "oracle_evidence_entities") else None
            out = extractor(ex, [ex.sentences[i] for i in idx], ents)
            ent[c].append(_set_counts(set(out.get("entities", ())), set(ex.gold_entities)))
            rel[c].append(_set_counts(set(out.get("relations", ())), set(ex.gold_relations)))
    res: dict = {"examples": len(examples), "evidence_selection": _agg(np.array(ev or [[0, 0, 0]])),
                 "conditions": {}}
    for c in CONDITIONS:
        ea, ra = np.array(ent[c] or [[0, 0, 0]]), np.array(rel[c] or [[0, 0, 0]])
        res["conditions"][c] = {"entities": _agg(ea), "relations": _agg(ra),
                                "entity_f1_ci": bootstrap_ci(_f1_from_counts(ea), len(ea), n_boot=n_boot, seed=seed),
                                "relation_f1_ci": bootstrap_ci(_f1_from_counts(ra), len(ra), n_boot=n_boot, seed=seed)}
    base = res["conditions"]["predicted"]
    res["headroom"] = {c: {k: _diff(res["conditions"][c][k]["f1"]["value"], base[k]["f1"]["value"])
                           for k in ("entities", "relations")} for c in CONDITIONS if c != "predicted"}
    return res


def _f1_from_counts(arr):
    def fn(ix):
        tp, fp, fn_ = (int(arr[ix, i].sum()) for i in range(3))
        d = 2 * tp + fp + fn_
        return 2 * tp / d if d else None
    return fn


def _diff(a, b):
    return None if a is None or b is None else a - b


# --------------------------------------------------------------------------- #
# 5. Confidence thresholds, abstention, risk-coverage
# --------------------------------------------------------------------------- #
def threshold_sweep(scores, truth, thresholds=None) -> list[dict]:
    """Predict positive iff score >= t. coverage = fraction predicted positive (flagged)."""
    s = np.asarray(scores, float)
    t = np.asarray(truth).astype(bool)
    if thresholds is None:
        thresholds = np.round(np.linspace(0, 1, 101), 2) if s.size and 0 <= s.min() and s.max() <= 1 \
            else np.unique(s)
    rows = []
    for th in thresholds:
        m = prf_counts(s >= th, t)
        rows.append({"threshold": float(th), "flagged": ratio(m["tp"] + m["fp"], m["n"]),
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]})
    return rows


def risk_coverage(confidence, correct) -> list[dict]:
    """Selective-prediction curve: keep every item with confidence >= c, for each distinct c (desc)."""
    c = np.asarray(confidence, float)
    ok = np.asarray(correct).astype(bool)
    n = len(c)
    pts = []
    for th in np.unique(c)[::-1]:
        keep = c >= th
        k = int(keep.sum())
        err = int((~ok[keep]).sum())
        pts.append({"threshold": float(th), "coverage": ratio(k, n), "risk": ratio(err, k),
                    "accuracy": ratio(k - err, k)})
    return pts


def aurc(points: list[dict]) -> dict:
    """Area under risk vs coverage by the trapezoid rule over the distinct-threshold points.

    Integrated from the first point's coverage to 1.0 (no extrapolation below it);
    ``mean_risk`` is the area divided by that coverage span.
    """
    cov = np.array([p["coverage"]["value"] for p in points])
    rk = np.array([p["risk"]["value"] for p in points])
    if len(cov) < 2:
        return {"area": None, "coverage_span": 0.0, "mean_risk": float(rk[0]) if len(rk) else None}
    area = float(np.sum((cov[1:] - cov[:-1]) * (rk[1:] + rk[:-1]) / 2.0))
    span = float(cov[-1] - cov[0])
    return {"area": area, "coverage_span": span, "mean_risk": area / span if span else None,
            "method": "trapezoid over distinct thresholds"}


def binary_selective(probs, truth, threshold=0.5):
    """(confidence, correct) for a binary classifier: confidence = max(p, 1-p)."""
    p = np.asarray(probs, float)
    return np.maximum(p, 1 - p), (p >= threshold) == np.asarray(truth).astype(bool)


def abstention_band_sweep(probs, truth, threshold=0.5, widths=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4)) -> list[dict]:
    """Abstain when |p - threshold| < w. Metrics are on answered items; costs are explicit."""
    p = np.asarray(probs, float)
    t = np.asarray(truth).astype(bool)
    rows = []
    for w in widths:
        ans = np.abs(p - threshold) >= w
        m = prf_counts((p >= threshold)[ans], t[ans])
        rows.append({"width": float(w), "answered": ratio(int(ans.sum()), len(p)),
                     "abstained": int((~ans).sum()), "abstained_true_positives": int((~ans & t).sum()),
                     "precision": m["precision"], "recall_on_answered": m["recall"], "f1_on_answered": m["f1"],
                     "recall_overall": ratio(m["tp"], int(t.sum()))})
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _read(path: Path):
    import pandas as pd
    s = path.suffix.lower()
    if s == ".parquet":
        return pd.read_parquet(path)
    if s in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def _emit(obj, out: Path | None):
    def strip(o):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")} if isinstance(o, dict) else o
    text = json.dumps(strip(obj), indent=2, ensure_ascii=False, default=float) + "\n"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}")
    else:
        sys.stdout.write(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rule-detector", "bm25-evidence", "evidence-classifiers", "sweep"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--seed", type=int, default=SEED)
        p.add_argument("--n-boot", type=int, default=1000)
        if name == "rule-detector":
            p.add_argument("--text-col", default="text")
            p.add_argument("--label-col", default=None, help="binary relevance label")
            p.add_argument("--type-cols", default=None, help="comma list, e.g. has_accident,has_disaster")
            p.add_argument("--lang-col", default=None)
        elif name in ("bm25-evidence", "evidence-classifiers"):
            p.add_argument("--group-col", default="article_id")
            p.add_argument("--sentence-col", default="sentence")
            p.add_argument("--label-col", default="label")
            if name == "bm25-evidence":
                p.add_argument("--query-col", default="target")
            else:
                p.add_argument("--target-col", default="target")
                p.add_argument("--target-type-col", default="target_type")
        else:
            p.add_argument("--score-col", required=True)
            p.add_argument("--label-col", required=True)
            p.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args(argv)
    df = _read(a.data)
    if a.cmd == "rule-detector":
        types = {}
        if a.type_cols:
            for c in a.type_cols.split(","):
                types[c.removeprefix("has_")] = df[c].to_numpy()
        res = evaluate_rule_detector(df[a.text_col], relevance=df[a.label_col].to_numpy() if a.label_col else None,
                                     type_labels=types or None, langs=df[a.lang_col] if a.lang_col else None,
                                     n_boot=a.n_boot, seed=a.seed)
    elif a.cmd == "bm25-evidence":
        res = evaluate_evidence_retrieval(df, group_col=a.group_col, query_col=a.query_col,
                                          sentence_col=a.sentence_col, label_col=a.label_col,
                                          n_boot=a.n_boot, seed=a.seed)
    elif a.cmd == "evidence-classifiers":
        res = fit_evidence_classifiers(df, sentence_col=a.sentence_col, label_col=a.label_col,
                                       group_col=a.group_col, target_col=a.target_col,
                                       target_type_col=a.target_type_col, seed=a.seed, n_boot=a.n_boot)
    else:
        s, y = df[a.score_col].to_numpy(), df[a.label_col].to_numpy()
        conf, ok = binary_selective(s, y, a.threshold)
        pts = risk_coverage(conf, ok)
        res = {"n": len(s), "threshold_sweep": threshold_sweep(s, y),
               "risk_coverage": pts, "aurc": aurc(pts),
               "abstention_band": abstention_band_sweep(s, y, a.threshold)}
    _emit(res, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
