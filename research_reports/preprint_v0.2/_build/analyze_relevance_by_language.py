"""Replicate the published relevance test confusion on the reconstructed seed-13 split using cached pipeline scores, then slice by language/source.
usage: python -I analyze_relevance_by_language.py <intake2_dir> <out_dir>"""
import sys, json, pathlib
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
IN, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
p1 = pd.read_parquet(IN / "data/staging/03_pass1_results.parquet")
y = (~p1.no_event.values).astype(int); idx = np.arange(len(y))
tr, tmp = train_test_split(idx, test_size=0.2, random_state=13, stratify=y); va, te = train_test_split(tmp, test_size=0.5, random_state=13, stratify=y[tmp])
rs = pd.read_parquet(IN / "data/generic/processed/relevance_scores.parquet")
meta = pq.read_table(IN / "data/staging/02_cleaned_articles.parquet", columns=["article_id", "source", "language"]).to_pandas().drop_duplicates("article_id")
THR = 0.09816574305295944
def conf(d):
    t = d.y.values; p = (d.p_relevant.values >= THR).astype(int)
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum()); fn = int(((p == 0) & (t == 1)).sum()); tn = int(((p == 0) & (t == 0)).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    out = {"n": len(d), "pos": int(t.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4), "specificity": round(tn / max(tn + fp, 1), 4), "flag_rate": round((tp + fp) / len(d), 4)}
    if 0 < t.sum() < len(t): out["roc_auc"] = round(float(roc_auc_score(t, d.p_relevant.values)), 4)
    return out
def mk(ix):
    d = p1.iloc[ix][["article_id"]].copy(); d["y"] = y[ix]
    return d.merge(rs[["article_id", "p_relevant"]], on="article_id", how="left").merge(meta, on="article_id", how="left")
rows = []
for name, ix in (("test", te), ("valid", va), ("train(in-sample)", tr)):
    d = mk(ix); res = {"split": name, "slice": "ALL", "missing_scores": int(d.p_relevant.isna().sum())}; d = d.dropna(subset=["p_relevant"])
    rows.append({**res, **conf(d)})
    if name == "test":
        for k in ("language", "source"):
            for v, g in d.groupby(k): rows.append({"split": name, "slice": f"{k}={v}", "missing_scores": 0, **conf(g)})
pd.DataFrame(rows).to_csv(OUT / "relevance_lineageA_replication_by_language.csv", index=False)
print(pd.DataFrame(rows).to_string())
