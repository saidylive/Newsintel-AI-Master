"""Entity-level (conlleval-style, exact span + type) metrics without the seqeval dependency.

Matches seqeval's default (non-strict) behaviour for well-formed BIO input: a span starts at ``B-X`` or at an
``I-X`` that does not continue a span of type X, and ends when the tag sequence leaves that type.
"""
from __future__ import annotations


def spans(tags):
    out, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                out.add((start, i, typ)); start, typ = None, None
            if t.startswith(("B-", "I-")):
                start, typ = i, t[2:]
    return out


def _counts(gold_seqs, pred_seqs):
    from collections import defaultdict
    per = defaultdict(lambda: [0, 0, 0])
    for g, p in zip(gold_seqs, pred_seqs):
        gs, ps = spans(g), spans(p)
        for s in gs & ps: per[s[2]][0] += 1
        for s in ps - gs: per[s[2]][1] += 1
        for s in gs - ps: per[s[2]][2] += 1
    return per


def _prf(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def precision_score(g, p, zero_division=0): c = _counts(g, p); return _prf(sum(v[0] for v in c.values()), sum(v[1] for v in c.values()), sum(v[2] for v in c.values()))[0]
def recall_score(g, p, zero_division=0): c = _counts(g, p); return _prf(sum(v[0] for v in c.values()), sum(v[1] for v in c.values()), sum(v[2] for v in c.values()))[1]
def f1_score(g, p, zero_division=0): c = _counts(g, p); return _prf(sum(v[0] for v in c.values()), sum(v[1] for v in c.values()), sum(v[2] for v in c.values()))[2]


def classification_report(g, p, zero_division=0, output_dict=True):
    c = _counts(g, p); rep = {}
    for k, (tp, fp, fn) in sorted(c.items()):
        pr, rc, f1 = _prf(tp, fp, fn); rep[k] = {"precision": pr, "recall": rc, "f1-score": f1, "support": tp + fn}
    return rep
