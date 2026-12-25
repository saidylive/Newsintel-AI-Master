#!/usr/bin/env python
"""Post-hoc analysis of a ``ml.training.retrain_v3`` run: breakdowns + grouped-bootstrap CIs.

    python -m ml.evaluation.analyze_retrain_v3 --task ner --run DIR --test-file ner_test.jsonl [--group-file groups.json] --out analysis.json

* ``--run``       the retrain_v3 output directory (reads ``test_predictions.jsonl``; labels only).
* ``--test-file`` the test jsonl of the SAME split (private; used only for source / language / grouping,
                  never copied into the output). Row ``i`` of the predictions = row ``i`` of this file.
* ``--group-file`` optional JSON list with one group id per test row (e.g. near-duplicate group ids from the
                  split manifest); default group = normalised sentence text.
Outputs overall + per-label + per-language + per-source P/R/F1 (NER: entity level; RE: accuracy / macro-F1 over the
classes with test support) with 95% percentile CIs from a multinomial bootstrap over GROUPS (seeded, 1,000 resamples),
plus support counts, and flags classes whose support is below 10.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.training._span_metrics import spans


def _norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"[^\w\u0980-\u09FF]+", " ", s).strip()


def _ci(v):
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def _boot_weights(groups, n, seed):
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))[inv].astype(float)


def analyze_ner(preds, test, groups, n_boot, seed):
    tp = np.zeros(len(preds)); fp = np.zeros(len(preds)); fn = np.zeros(len(preds)); per = defaultdict(lambda: np.zeros((len(preds), 3)))
    for k, r in enumerate(preds):
        g, p = spans(r["gold"]), spans(r["pred"])
        tp[k], fp[k], fn[k] = len(g & p), len(p - g), len(g - p)
        for s in g & p: per[s[2]][k, 0] += 1
        for s in p - g: per[s[2]][k, 1] += 1
        for s in g - p: per[s[2]][k, 2] += 1
    def f(a, b, c): pr = a / max(a + b, 1e-12); rc = a / max(a + c, 1e-12); return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)
    def block(mask, label):
        a, b, c = tp[mask].sum(), fp[mask].sum(), fn[mask].sum(); pr, rc, f1 = f(a, b, c)
        ws = []
        for w in _boot_weights(groups[mask], n_boot, seed):
            ws.append(f((tp[mask] * w).sum(), (fp[mask] * w).sum(), (fn[mask] * w).sum())[2])
        return {"slice": label, "sentences": int(mask.sum()), "gold_entities": int(a + c), "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4), "f1_ci95": _ci(ws)}
    allm = np.ones(len(preds), bool); out = {"overall": block(allm, "ALL")}
    out["by_language"] = [block(np.array([r.get("lang") == l for r in test]), f"lang={l}") for l in sorted({r.get("lang") for r in test})]
    out["by_source"] = [block(np.array([r.get("source") == s for r in test]), f"source={s}") for s in sorted({r.get("source") for r in test})]
    pl = []
    for t, m in sorted(per.items()):
        a, b, c = m.sum(0); pr, rc, f1 = f(a, b, c); pl.append({"type": t, "support": int(a + c), "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4), "low_support(<10)": bool(a + c < 10)})
    out["per_label"] = pl
    return out


def analyze_re(preds, test, groups, n_boot, seed):
    labs = sorted({r["gold"] for r in preds} | {r["pred"] for r in preds}); idx = {l: i for i, l in enumerate(labs)}; K = len(labs)
    y = np.array([idx[r["gold"]] for r in preds]); p = np.array([idx[r["pred"]] for r in preds])
    def m(mask, w=None):
        w = np.ones(len(y)) if w is None else w; w = w * mask
        cm = np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K); tpv = np.diag(cm); sup = cm.sum(1); prd = cm.sum(0)
        den = 2 * tpv + (prd - tpv) + (sup - tpv); f1 = np.where(den > 0, 2 * tpv / np.maximum(den, 1e-12), 0)
        return float(tpv.sum() / max(w.sum(), 1e-12)), float(f1[sup > 0].mean()) if (sup > 0).any() else 0.0
    def block(mask, label):
        a, f1 = m(mask); bs = [m(mask, w) for w in _boot_weights(groups, n_boot, seed)]
        return {"slice": label, "n": int(mask.sum()), "accuracy": round(a, 4), "macro_f1_supported_classes": round(f1, 4), "accuracy_ci95": _ci([b[0] for b in bs]), "macro_f1_ci95": _ci([b[1] for b in bs])}
    allm = np.ones(len(y), bool); out = {"overall": block(allm, "ALL")}
    out["by_source"] = [block(np.array([r.get("source") == s for r in test]), f"source={s}") for s in sorted({r.get("source") for r in test})]
    pr = []
    for l in labs:
        i = idx[l]; tpv = int(((y == i) & (p == i)).sum()); sup = int((y == i).sum()); prd = int((p == i).sum())
        pre = tpv / prd if prd else 0.0; rec = tpv / sup if sup else 0.0; pr.append({"relation": l, "support": sup, "precision": round(pre, 4), "recall": round(rec, 4), "f1": round(2 * pre * rec / (pre + rec) if pre + rec else 0.0, 4), "low_support(<10)": bool(sup < 10)})
    out["per_relation"] = pr
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("ner", "re"), required=True); ap.add_argument("--run", required=True); ap.add_argument("--test-file", required=True)
    ap.add_argument("--group-file", default=None); ap.add_argument("--out", required=True); ap.add_argument("--bootstrap", type=int, default=1000); ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    preds = [json.loads(l) for l in open(Path(a.run) / "test_predictions.jsonl", encoding="utf-8")]
    test = [json.loads(l) for l in open(a.test_file, encoding="utf-8")]
    if len(preds) != len(test):
        raise SystemExit(f"prediction rows ({len(preds)}) != test rows ({len(test)}): predictions are not aligned to this split file")
    if a.group_file: groups = np.array(json.load(open(a.group_file)))
    else: groups = np.array([_norm(" ".join(r["tokens"]) if a.task == "ner" else r["text"]) for r in test])
    res = (analyze_ner if a.task == "ner" else analyze_re)(preds, test, groups, a.bootstrap, a.seed)
    res = {"task": a.task, "run": Path(a.run).name, "bootstrap_resamples": a.bootstrap, "grouping": "group file" if a.group_file else "normalised sentence", **res}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n"); print(json.dumps(res["overall"], indent=1)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
