"""Independent evaluation of the EXISTING published checkpoints on the ORIGINAL test sets with leaked rows removed
(no retraining, no re-arranged partitions: removed rows are those whose normalised sentence also occurs in the training split).
usage: python -I analyze_filtered_original_eval.py <intake2_dir> <drive_intake_dir> <out_json>"""
import sys, json, re, unicodedata, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
IN, DI, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
def norm(s): return re.sub(r"[^\w\u0980-\u09FF]+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()
res = {}
# ---------------- evidence: predictions parquet (n=13,469) vs training sentences
ev = pd.read_parquet(f"{DI}/evidence_test_predictions.parquet")
tr = set(norm(json.loads(l)["sentence"]) for l in open(f"{IN}/data/generic/processed/evidence_train.jsonl", encoding="utf-8"))
ev["leak"] = ev.sentence.map(norm).isin(tr)
def prf(d):
    y, p, s = d.gold.values, d.pred.values, d.prob.values; tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1); o = {"n": len(d), "pos": int(y.sum()), "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / max(pr + rc, 1e-9), 4)}
    if 0 < y.sum() < len(y): o["roc_auc"] = round(float(roc_auc_score(y, s)), 4)
    return o
def boot(d, B=1000, seed=13):
    # grouped bootstrap by (source, target): the unit that shares a claim/question/event target
    g = (d.source + "|" + d.target).values; u, inv = np.unique(g, return_inverse=True); rng = np.random.default_rng(seed); y = d.gold.values; p = d.pred.values; f = []
    for _ in range(B):
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv].astype(float)
        tp = (w * ((p == 1) & (y == 1))).sum(); fp = (w * ((p == 1) & (y == 0))).sum(); fn = (w * ((p == 0) & (y == 1))).sum(); f.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    return [round(float(np.percentile(f, 2.5)), 4), round(float(np.percentile(f, 97.5)), 4)]
res["evidence"] = {"definition": "test rows whose normalised sentence occurs in the training split are removed (leaked)",
    "original_all": {**prf(ev), "f1_ci95_grouped_by_source_target": boot(ev)}, "removed_rows": int(ev.leak.sum()), "removed_rate": round(float(ev.leak.mean()), 4),
    "filtered_all": {**prf(ev[~ev.leak]), "f1_ci95_grouped_by_source_target": boot(ev[~ev.leak])}, "removed_only": prf(ev[ev.leak])}
for src in sorted(ev.source.unique()):
    a, b = ev[ev.source == src], ev[(ev.source == src) & ~ev.leak]
    res["evidence"][f"source={src}"] = {"original": prf(a), "filtered": prf(b), "removed": int(len(a) - len(b))}
for lang in ("bn", "en"):
    n = ev[(ev.source == "newsintel") & (ev.language == lang)]; res["evidence"][f"newsintel_{lang}"] = {"original": prf(n), "filtered": prf(n[~n.leak])}
# ---------------- relevance / event-type: worst/best-case effect of dropping the near-duplicate test rows
def f1_from(tp, fp, fn): return 2 * tp / max(2 * tp + fp + fn, 1e-9)
def bounds(cells, k):
    tp, fp, fn, tn = cells; best = worst = f1_from(tp, fp, fn); base = best
    for a in range(0, min(k, tp) + 1):
        for b in range(0, min(k - a, fp) + 1):
            for c in range(0, min(k - a - b, fn) + 1):
                v = f1_from(tp - a, fp - b, fn - c); best = max(best, v); worst = min(worst, v)
    return {"baseline_f1": round(base, 4), "min_f1_after_removal": round(worst, 4), "max_f1_after_removal": round(best, 4), "max_abs_change": round(max(base - worst, best - base), 4)}
res["relevance"] = {"published_confusion": {"tp": 720, "fp": 103, "fn": 28, "tn": 273}, "test_rows_with_near_dup_in_train": 6, "test_rows_in_any_cross_partition_near_dup": 7, "bounds_removing_6_rows": bounds((720, 103, 28, 273), 6), "bounds_removing_7_rows": bounds((720, 103, 28, 273), 7),
    "incident_overlap_test_articles": 25, "bounds_removing_25_rows": bounds((720, 103, 28, 273), 25), "note": "exact rows not recoverable from the audit counts: worst/best case over which rows are removed"}
json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res, indent=1)[:3500])
