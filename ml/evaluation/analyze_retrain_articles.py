#!/usr/bin/env python
"""Per-language / per-source / per-class tables with grouped-bootstrap CIs for a ``ml.training.retrain_v3_articles`` run.

    python -m ml.evaluation.analyze_retrain_articles --task relevance|event_type|evidence \
        --run <run dir> --test-file <private test.jsonl of the SAME split> --out analysis.json [--csv tables.csv]

* ``--run``       the run directory (reads ``test_predictions.jsonl``: row index, gold, probability, prediction — no text).
* ``--test-file`` the private test jsonl; used ONLY for language / source / class / group metadata (never copied out).
* CIs: percentile 95% intervals of a multinomial bootstrap over GROUPS (relevance / event_type: ``article_id``;
  evidence: ``document_id``), 1,000 draws, seed 13. Every row reports its test support; slices with < 10 positives are flagged.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ml.evaluation.analyze_retrain_v3 import _boot_weights
from ml.training.retrain_v3_articles import EVENT_LABELS, RANK_KEYS, mean_ranking, ranking_by_unit

MIN_POS = 10


def _ci(draws):
    a = np.array([d for d in draws if d is not None and not np.isnan(d)], dtype=float)
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)] if len(a) >= 2 else None


def _prf(y, p, w):
    tp = float((w * ((y == 1) & (p == 1))).sum()); fp = float((w * ((y == 0) & (p == 1))).sum()); fn = float((w * ((y == 1) & (p == 0))).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def _auc(y, s, w):
    from sklearn.metrics import roc_auc_score
    keep = w > 0
    yy = y[keep]
    if len(set(yy.tolist())) < 2:
        return None
    return float(roc_auc_score(yy, s[keep], sample_weight=w[keep]))


def boot_slice(fn, mask, groups, n_boot, seed):
    """fn(idx, w) -> {metric: value|None}; returns {metric: {value, ci95}} with a bootstrap over the groups inside the slice."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None
    point = fn(idx, np.ones(len(idx)))
    draws = {k: [] for k in point}
    for w in _boot_weights(groups[idx], n_boot, seed):
        d = fn(idx, w)
        for k in point:
            draws[k].append(d[k])
    return {k: {"value": None if v is None else round(float(v), 4), "ci95": _ci(draws[k])} for k, v in point.items()}


# ── per-task metric functions ──
def _binary_fn(y, p, s):
    def fn(idx, w):
        pr, rc, f1 = _prf(y[idx], p[idx], w)
        return {"precision": pr, "recall": rc, "f1": f1, "roc_auc": _auc(y[idx], s[idx], w)}
    return fn


def _macro_fn(Y, P):
    def fn(idx, w):
        out, f1s = {}, []
        for j, l in enumerate(EVENT_LABELS):
            pr, rc, f1 = _prf(Y[idx, j], P[idx, j], w)
            out[f"f1_{l}"] = f1
            if (w * Y[idx, j]).sum() > 0:
                f1s.append(f1)
        out["macro_f1_supported"] = float(np.mean(f1s)) if f1s else None
        tp = sum(float((w * ((Y[idx, j] == 1) & (P[idx, j] == 1))).sum()) for j in range(3))
        fp = sum(float((w * ((Y[idx, j] == 0) & (P[idx, j] == 1))).sum()) for j in range(3))
        fn_ = sum(float((w * ((Y[idx, j] == 1) & (P[idx, j] == 0))).sum()) for j in range(3))
        out["micro_f1"] = 2 * tp / (2 * tp + fp + fn_) if 2 * tp + fp + fn_ else 0.0
        return out
    return fn


def _slices(test, extra=()):
    cols = ["language", "source", *extra]
    out = [("ALL", "ALL", np.ones(len(test), bool))]
    for c in cols:
        vals = sorted({str(r.get(c)) for r in test})
        for v in vals:
            out.append((c, v, np.array([str(r.get(c)) == v for r in test])))
    return out


def analyze(task, preds, test, n_boot=1000, seed=13):
    """preds: list of {row, gold, prob, pred}; test: the private test rows (joined by ``row``)."""
    rows = np.array([r["row"] for r in preds])
    if rows.max() >= len(test) or len(set(rows.tolist())) != len(rows):
        raise SystemExit("prediction row indices do not fit this test file (misaligned split)")
    test = [test[i] for i in rows]
    gcol = "document_id" if task == "evidence" else "article_id"
    groups = np.array([str(r[gcol]) for r in test])
    res = {"task": task, "bootstrap_resamples": n_boot, "bootstrap_seed": seed, "group_column": gcol, "n_groups": int(len(set(groups.tolist()))), "tables": {}}
    if task == "event_type":
        Y = np.array([r["gold"] for r in preds]); P = np.array([r["pred"] for r in preds]); S = np.array([r["prob"] for r in preds])
        mfn = _macro_fn(Y, P)
        t = []
        for kind, val, mask in _slices(test):
            m = boot_slice(mfn, mask, groups, n_boot, seed)
            if m is None:
                continue
            t.append({"slice_type": kind, "slice": val, "n": int(mask.sum()), "support": {l: int(Y[mask, j].sum()) for j, l in enumerate(EVENT_LABELS)}, "metrics": m})
        res["tables"]["macro_and_per_label_f1_by_slice"] = t
        pl = []
        for j, l in enumerate(EVENT_LABELS):
            fn = _binary_fn(Y[:, j], P[:, j], S[:, j])
            for kind, val, mask in _slices(test):
                m = boot_slice(fn, mask, groups, n_boot, seed)
                if m is None:
                    continue
                sup = int(Y[mask, j].sum())
                pl.append({"label": l, "slice_type": kind, "slice": val, "n": int(mask.sum()), "support": sup, "low_support(<10)": sup < MIN_POS, "metrics": m})
        res["tables"]["per_label_by_slice"] = pl
        return res
    y = np.array([int(r["gold"]) for r in preds]); p = np.array([int(r["pred"]) for r in preds]); s = np.array([float(r["prob"]) for r in preds])
    fn = _binary_fn(y, p, s)
    extra = ("target_type",) if task == "evidence" else ()
    t = []
    for kind, val, mask in _slices(test, extra):
        m = boot_slice(fn, mask, groups, n_boot, seed)
        if m is None:
            continue
        sup = int(y[mask].sum())
        t.append({"slice_type": kind, "slice": val, "n": int(mask.sum()), "support_positives": sup, "support_negatives": int(mask.sum() - sup), "low_support(<10)": sup < MIN_POS, "metrics": m})
    res["tables"]["binary_by_slice"] = t
    if task == "relevance":  # per-class = per gold combination: share predicted relevant (recall for event combos, false-positive rate for 'none')
        combos = np.array([str(r.get("combo", "")) or "none" for r in test])
        pc = []
        for c in sorted(set(combos.tolist())):
            mask = combos == c

            def cf(idx, w):
                return {"predicted_relevant_rate": float((w * p[idx]).sum() / w.sum()) if w.sum() else None}
            m = boot_slice(cf, mask, groups, n_boot, seed)
            pc.append({"gold_combo": c, "n": int(mask.sum()), "gold_relevant_share": round(float(y[mask].mean()), 4), "low_support(<10)": int(mask.sum()) < MIN_POS, "metrics": m})
        res["tables"]["predicted_relevant_rate_by_combo"] = pc
    else:  # evidence ranking by (document, target) unit; bootstrap over documents
        keys = [(r["document_id"], r["target_type"], r["target"]) for r in test]
        per_unit = ranking_by_unit(keys, s, y)
        ukeys = list(per_unit)
        udoc = np.array([str(k[0]) for k in ukeys])
        umeta = {}
        for k, r in zip(keys, test):
            umeta[k] = r
        M = np.array([[per_unit[k][m] for m in RANK_KEYS] for k in ukeys])
        rt = []
        for c in ["language", "source", "target_type"]:
            for v in [None, *sorted({str(umeta[k][c]) for k in ukeys})]:
                mask = np.ones(len(ukeys), bool) if v is None else np.array([str(umeta[k][c]) == v for k in ukeys])
                if v is None and c != "language":
                    continue

                def rf(idx, w):
                    return {m: float((w * M[idx, j]).sum() / w.sum()) if w.sum() else None for j, m in enumerate(RANK_KEYS)}
                m_ = boot_slice(rf, mask, udoc, n_boot, seed) if len(ukeys) else None
                if m_ is None:
                    continue
                rt.append({"slice_type": "ALL" if v is None else c, "slice": "ALL" if v is None else v, "n_units": int(mask.sum()), "low_support(<10)": int(mask.sum()) < MIN_POS, "metrics": m_})
        res["tables"]["ranking_by_slice"] = rt
        res["ranking_unit"] = "(document_id, target_type, target); only units with >=1 positive and >=2 sentences; CI = bootstrap over documents"
        res["ranking_overall_point"] = mean_ranking(per_unit)
    return res


def flatten(res):
    rows = []
    for name, table in res["tables"].items():
        for r in table:
            for m, v in r["metrics"].items() if r.get("metrics") else []:
                rows.append({"table": name, "label": r.get("label", r.get("gold_combo", "")), "slice_type": r.get("slice_type", ""), "slice": r.get("slice", ""),
                             "n": r.get("n", r.get("n_units", "")), "support": json.dumps(r["support"]) if isinstance(r.get("support"), dict) else r.get("support", r.get("support_positives", "")),
                             "low_support": r.get("low_support(<10)", ""), "metric": m, "value": v["value"], "ci_lo": (v["ci95"] or [None, None])[0], "ci_hi": (v["ci95"] or [None, None])[1]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("relevance", "event_type", "evidence"), required=True)
    ap.add_argument("--run", required=True); ap.add_argument("--test-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None); ap.add_argument("--bootstrap", type=int, default=1000); ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    preds = [json.loads(l) for l in open(Path(a.run) / "test_predictions.jsonl", encoding="utf-8")]
    test = [json.loads(l) for l in open(a.test_file, encoding="utf-8") if l.strip()]
    res = analyze(a.task, preds, test, a.bootstrap, a.seed)
    res["run"] = Path(a.run).name
    mf = Path(a.run) / "model_manifest.json"
    res["run_status"] = json.loads(mf.read_text()).get("status") if mf.exists() else None
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    if a.csv:
        rows = flatten(res)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["table"]); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: res[k] for k in ("task", "run", "run_status", "n_groups")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
