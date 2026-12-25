"""Reconstruct the lineage-A event-type 80/10/10 split (train_event_classifier.py) and score cached pipeline probabilities at the shipped thresholds.
usage: python -I analyze_eventtype_by_language.py <intake2_dir> <out_dir>"""
import sys, pathlib, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
IN, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
p1 = pd.read_parquet(IN / "data/staging/03_pass1_results.parquet")
F = ["has_accident", "has_disaster", "has_crime"]; L = ["accident", "disaster", "crime"]; THR = {"accident": .675, "disaster": .75, "crime": .55}
p1["is_target"] = p1[F].any(axis=1); kept = p1[p1.no_event | p1.is_target].copy().reset_index(drop=True); y = kept[F].astype(int).to_numpy()
combo = ["".join(map(str, r)) for r in y]; cnt = pd.Series(combo).value_counts(); strat = [c if cnt[c] >= 4 else "rare" for c in combo]
idx = np.arange(len(kept)); tr, tmp = train_test_split(idx, test_size=.2, random_state=13, stratify=strat)
st = [strat[i] for i in tmp]; vc = pd.Series(st).value_counts(); st = [c if vc[c] >= 2 else "rare" for c in st]
va, te = train_test_split(tmp, test_size=.5, random_state=13, stratify=st)
info = {"p1_rows": len(p1), "kept": len(kept), "dropped_crop_only": len(p1) - len(kept), "train": len(tr), "valid": len(va), "test": len(te),
        "checkpoint_steps_per_epoch_x_bs16": 560 * 16, "test_label_counts": {l: int(y[te, i].sum()) for i, l in enumerate(L)}, "test_no_event": int((y[te].sum(1) == 0).sum())}
sc = pd.read_parquet(IN / "data/generic/processed/event_type_scores.parquet")
meta = pq.read_table(IN / "data/staging/02_cleaned_articles.parquet", columns=["article_id", "source", "language"]).to_pandas().drop_duplicates("article_id")
def prf(t, p):
    tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1); return {"tp": tp, "fp": fp, "fn": fn, "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / max(pr + rc, 1e-9), 4), "support": int(t.sum())}
def score(ix, name):
    d = kept.iloc[ix][["article_id"]].copy()
    for i, l in enumerate(L): d["y_" + l] = y[ix, i].astype(bool)
    d = d.merge(sc, on="article_id", how="left").merge(meta, on="article_id", how="left"); miss = int(d.p_accident.isna().sum()); d = d.dropna(subset=["p_accident"])
    rows = []
    def block(g, tag):
        f1s = []; 
        for l in L:
            m = prf(g["y_" + l].values, (g["p_" + l].values >= THR[l])); f1s.append(m["f1"]); rows.append({"split": name, "slice": tag, "label": l, "n": len(g), **m})
        any_t = np.column_stack([g["y_" + l].values for l in L]).any(1); any_p = np.column_stack([g["p_" + l].values >= THR[l] for l in L]).any(1)
        isev = prf(any_t, any_p); rows.append({"split": name, "slice": tag, "label": "MACRO-F1(3 labels)", "n": len(g), "f1": round(float(np.mean(f1s)), 4)}); rows.append({"split": name, "slice": tag, "label": "is_event", "n": len(g), **isev})
    block(d, "ALL"); 
    if name == "test":
        for k in ("language", "source"):
            for v, g in d.groupby(k): block(g, f"{k}={v}")
    return rows, miss
rows, miss = score(te, "test"); info["test_missing_scores"] = miss
vr, vm = score(va, "valid"); rows += vr; info["valid_missing_scores"] = vm
pd.DataFrame(rows).to_csv(OUT / "eventtype_lineageA_replication_by_language.csv", index=False); json.dump(info, open(OUT / "eventtype_lineageA_reconstruction.json", "w"), indent=1)
print(json.dumps(info, indent=1)); print(pd.DataFrame(rows)[lambda d: d.label.isin(["MACRO-F1(3 labels)", "is_event"]) & (d.split == "test")].to_string())
