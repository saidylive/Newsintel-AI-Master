#!/usr/bin/env python
"""CPU baselines on the joint random split and the three hold-outs (preprint v0.4).

SAME code path for every design (``design_rows``):
  relevance   : keyword rule (``ml.evaluation.baselines.RuleBasedDetector``, positive iff >=1 hit);
                TF-IDF (1-2 grams) + logistic regression, threshold chosen on VALID only, TEST scored once.
  event type  : keyword rule per type; TF-IDF + one-vs-rest LR (per-type threshold on VALID only);
                macro-F1 over accident / disaster / crime (types without positives in a slice/resample are
                skipped in the average; per-type rows are reported as well).
Uncertainty: percentile bootstrap, 1,000 draws, seed 13, resampling GROUPS (joint article groups: exact /
near-duplicate / id-suffix / incident / shared-evidence-sentence) of the test set.
Per-language slices (``language`` column of the split files) with >= 20 test rows.

These are NOT the XLM-R models (BLOCKED here: need a GPU).  Input = PRIVATE split files (contain text);
output = metrics only.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data_splits.split_joint import HOLDOUT_DESIGNS, article_groups, load_joint_frame
from ml.evaluation.baselines import RuleBasedDetector, bootstrap_ci, f1_stat, prf_counts
from ml.evaluation.baselines_v3 import _best_threshold

SEED = 13
N_BOOT = 1000
TYPES = ("accident", "disaster", "crime")
FLAGS = {"accident": "has_accident", "disaster": "has_disaster", "crime": "has_crime"}
MIN_SLICE = 20
CSV_FIELDS = ["design", "task", "model", "slice", "n_test", "n_positive", "metric", "value", "ci_lo", "ci_hi",
              "precision", "recall", "threshold_selected_on_valid", "n_train", "n_valid", "note"]


def _jsonl(p) -> pd.DataFrame:
    with open(p, encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def load_design(base: Path) -> dict:
    return {t: {p: _jsonl(base / t / f"{p}.jsonl") for p in ("train", "valid", "test")} for t in ("relevance", "event_type")}


def macro_f1_stat(pred: np.ndarray, truth: np.ndarray):
    """stat(idx) -> mean F1 over types that have >=1 positive in the (re)sample."""
    def fn(idx):
        vals = []
        for j in range(truth.shape[1]):
            t = truth[idx, j].astype(bool)
            if not t.any():
                continue
            p = pred[idx, j].astype(bool)
            tp = int((p & t).sum())
            vals.append(2 * tp / (2 * tp + int((p & ~t).sum()) + int((~p & t).sum())))
        return float(np.mean(vals)) if vals else None
    return fn


def _slices(langs: np.ndarray):
    yield "all", np.ones(len(langs), dtype=bool)
    for l in sorted(set(langs)):
        m = langs == l
        if m.sum() >= MIN_SLICE:
            yield str(l), m


def _emit(rows, design, task, model, sl, n, npos, metric, ci, pr=None, thr=None, ntr=None, nva=None, note=""):
    rows.append({"design": design, "task": task, "model": model, "slice": sl, "n_test": n, "n_positive": npos,
                 "metric": metric, "value": ci["point"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                 "precision": None if pr is None else pr["precision"]["value"],
                 "recall": None if pr is None else pr["recall"]["value"],
                 "threshold_selected_on_valid": thr, "n_train": ntr, "n_valid": nva, "note": note})


def design_rows(design: str, D: dict, gmap: dict) -> list[dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    rows: list[dict] = []
    det = RuleBasedDetector()
    # ---------------- relevance
    R = D["relevance"]
    ytr, yva, yte = (R[k]["relevant"].to_numpy().astype(int) for k in ("train", "valid", "test"))
    te = R["test"]
    langs = te["language"].fillna("unknown").to_numpy()
    grp = np.array([gmap[a] for a in te["article_id"]])
    sc = det.score_frame(list(te["text"]))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True)
    Xtr = vec.fit_transform(R["train"]["text"])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(Xtr, ytr)
    pva = clf.predict_proba(vec.transform(R["valid"]["text"]))[:, 1]
    thr = _best_threshold(pva, yva)
    pte = clf.predict_proba(vec.transform(te["text"]))[:, 1]
    for model, pred, t in (("keyword_rule", sc["any"] >= 1, None), ("tfidf_lr", pte >= thr, round(thr, 4))):
        for sl, m in _slices(langs):
            ci = bootstrap_ci(f1_stat(pred[m], yte[m]), int(m.sum()), n_boot=N_BOOT, seed=SEED, groups=grp[m])
            _emit(rows, design, "relevance", model, sl, int(m.sum()), int(yte[m].sum()), "F1", ci,
                  prf_counts(pred[m], yte[m]), t, len(ytr), len(yva))
    # ---------------- event type
    E = D["event_type"]
    Ytr, Yva, Yte = (E[k][[FLAGS[t] for t in TYPES]].to_numpy().astype(int) for k in ("train", "valid", "test"))
    te = E["test"]
    langs = te["language"].fillna("unknown").to_numpy()
    grp = np.array([gmap[a] for a in te["article_id"]])
    sc = det.score_frame(list(te["text"]))
    vec2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True)
    X2 = vec2.fit_transform(E["train"]["text"])
    Xv, Xt = vec2.transform(E["valid"]["text"]), vec2.transform(te["text"])
    preds = {"keyword_rule": np.stack([sc[t] >= 1 for t in TYPES], 1)}
    P = np.zeros((len(te), len(TYPES)), dtype=bool)
    thrs = {}
    for j, t in enumerate(TYPES):
        if Ytr[:, j].sum() == 0 or Ytr[:, j].sum() == len(Ytr):
            thrs[t] = None            # no variation in train: predict all-negative, flagged in note
            continue
        m_ = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(X2, Ytr[:, j])
        thr_j = _best_threshold(m_.predict_proba(Xv)[:, 1], Yva[:, j]) if Yva[:, j].any() else 0.5
        thrs[t] = round(float(thr_j), 4)
        P[:, j] = m_.predict_proba(Xt)[:, 1] >= thr_j
    preds["tfidf_lr"] = P
    for model, pred in preds.items():
        for sl, m in _slices(langs):
            note = "macro over types with >=1 test positive in the slice/resample"
            ci = bootstrap_ci(macro_f1_stat(pred[m], Yte[m]), int(m.sum()), n_boot=N_BOOT, seed=SEED, groups=grp[m])
            _emit(rows, design, "event_type", model, sl, int(m.sum()), int(Yte[m].any(1).sum()), "macro_F1", ci,
                  None, None, len(Ytr), len(Yva), note)
            for j, t in enumerate(TYPES):
                ci = bootstrap_ci(f1_stat(pred[m][:, j], Yte[m][:, j]), int(m.sum()), n_boot=N_BOOT, seed=SEED, groups=grp[m])
                _emit(rows, design, f"event_type:{t}", model, sl, int(m.sum()), int(Yte[m][:, j].sum()), "F1", ci,
                      prf_counts(pred[m][:, j], Yte[m][:, j]), thrs[t] if model == "tfidf_lr" else None, len(Ytr), len(Yva),
                      "train has no variation for this type: all-negative prediction" if (model == "tfidf_lr" and thrs[t] is None) else "")
    return rows


def run_baselines(source_root, private_dir, out_csv, out_json=None) -> int:
    fr, _ = load_joint_frame(source_root)
    from ml.data_splits import io as sio
    ev = sio.load_rows(source_root, "evidence")
    gr = article_groups(fr, ev)
    gmap = dict(zip(fr["article_id"], gr.group_of.tolist()))
    P = Path(private_dir)
    designs = {"joint_random": P}
    for d in HOLDOUT_DESIGNS:
        if (P / "holdouts" / d).exists():
            designs[d] = P / "holdouts" / d
    rows, sizes = [], {}
    for name, base in designs.items():
        D = load_design(base)
        sizes[name] = {t: {p: len(x) for p, x in v.items()} for t, v in D.items()}
        rows += design_rows(name, D, gmap)
        print(name, "done", sizes[name]["relevance"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (round(r[k], 4) if isinstance(r[k], float) else r[k])) for k in CSV_FIELDS})
    if out_json:
        Path(out_json).write_text(json.dumps({"seed": SEED, "n_boot": N_BOOT, "sizes": sizes, "rows": rows}, indent=1,
                                             default=float) + "\n", encoding="utf-8")
    print("wrote", out_csv)
    return 0
