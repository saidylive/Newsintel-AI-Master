"""Run the shipped INT8 ONNX relevance and event-type bundles on the reconstructed lineage-A test splits (title+"\\n"+body, max_len 256).
usage: python -I analyze_int8_accuracy.py <intake2_dir> <out_dir>   (needs onnxruntime, tokenizers, pyarrow, scikit-learn)"""
import sys, json, pathlib, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, onnxruntime as ort
from tokenizers import Tokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
IN, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
p1 = pd.read_parquet(IN / "data/staging/03_pass1_results.parquet")
F = ["has_accident", "has_disaster", "has_crime"]; L = ["accident", "disaster", "crime"]; TH = {"accident": .675, "disaster": .75, "crime": .55}; RT = 0.09816574305295944
# relevance test split
yr = (~p1.no_event.values).astype(int); idx = np.arange(len(yr))
tr, tmp = train_test_split(idx, test_size=.2, random_state=13, stratify=yr); va, te_r = train_test_split(tmp, test_size=.5, random_state=13, stratify=yr[tmp])
# event-type test split
p1["is_target"] = p1[F].any(axis=1); kept = p1[p1.no_event | p1.is_target].reset_index(drop=True); ye = kept[F].astype(int).to_numpy()
combo = ["".join(map(str, r)) for r in ye]; cnt = pd.Series(combo).value_counts(); strat = [c if cnt[c] >= 4 else "rare" for c in combo]
ie = np.arange(len(kept)); tr2, tmp2 = train_test_split(ie, test_size=.2, random_state=13, stratify=strat)
st = [strat[i] for i in tmp2]; vc = pd.Series(st).value_counts(); st = [c if vc[c] >= 2 else "rare" for c in st]; va2, te_e = train_test_split(tmp2, test_size=.5, random_state=13, stratify=st)
need = set(p1.article_id.iloc[te_r]) | set(kept.article_id.iloc[te_e]); text = {}
for b in pq.ParquetFile(IN / "data/staging/02_cleaned_articles.parquet").iter_batches(batch_size=50000, columns=["article_id", "title", "body"]):
    d = b.to_pandas(); d = d[d.article_id.isin(need)]
    for r in d.itertuples(): text.setdefault(r.article_id, f"{r.title or ''}\n{r.body or ''}".strip())
def run(model_dir, texts, kind, bs=16):
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json")); tok.enable_truncation(max_length=256); tok.enable_padding(pad_id=1, pad_token="<pad>")
    s = ort.InferenceSession(str(model_dir / "model_int8.onnx"), providers=["CPUExecutionProvider"]); names = {i.name for i in s.get_inputs()}; out = []
    for i in range(0, len(texts), bs):
        enc = tok.encode_batch(texts[i:i + bs]); feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64), "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        out.append(s.run(None, {k: v for k, v in feed.items() if k in names})[0])
    z = np.concatenate(out); return (np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))[:, 1] if kind == "softmax" else 1 / (1 + np.exp(-z))
res = {}
t0 = time.time(); ids = p1.article_id.iloc[te_r].tolist(); p = run(IN / "models/generic/relevance/xlmr_relevance_onnx", [text[a] for a in ids], "softmax"); y = yr[te_r]
pred = p >= RT; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
pr = tp / (tp + fp); rc = tp / (tp + fn); res["relevance_int8"] = {"n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / (pr + rc), 4), "roc_auc": round(float(roc_auc_score(y, p)), 4), "specificity": round(tn / (tn + fp), 4), "seconds": round(time.time() - t0, 1)}
rs = pd.read_parquet(IN / "data/generic/processed/relevance_scores.parquet").set_index("article_id").p_relevant
c = pd.Series(p, index=ids).to_frame("int8").join(rs.rename("cached"), how="inner"); res["relevance_int8_vs_cached"] = {"n": len(c), "corr": round(float(c.corr().iloc[0, 1]), 5), "mean_abs_diff": round(float((c.int8 - c.cached).abs().mean()), 5), "label_agreement_at_thr": round(float(((c.int8 >= RT) == (c.cached >= RT)).mean()), 5)}
t0 = time.time(); ids2 = kept.article_id.iloc[te_e].tolist(); P = run(IN / "models/generic/event_type/xlmr_event_type_onnx", [text[a] for a in ids2], "sigmoid"); Y = ye[te_e]
f1s = {}
for i, l in enumerate(L):
    pp = P[:, i] >= TH[l]; t = Y[:, i] == 1; tp = int((pp & t).sum()); fp = int((pp & ~t).sum()); fn = int((~pp & t).sum()); a = tp / max(tp + fp, 1); b = tp / max(tp + fn, 1); f1s[l] = {"precision": round(a, 4), "recall": round(b, 4), "f1": round(2 * a * b / max(a + b, 1e-9), 4), "support": int(t.sum())}
anyp = np.column_stack([P[:, i] >= TH[l] for i, l in enumerate(L)]).any(1); anyt = (Y.sum(1) > 0); tp = int((anyp & anyt).sum()); fp = int((anyp & ~anyt).sum()); fn = int((~anyp & anyt).sum()); a = tp / (tp + fp); b = tp / (tp + fn)
res["event_type_int8"] = {"n": len(Y), "per_label": f1s, "macro_f1": round(float(np.mean([v["f1"] for v in f1s.values()])), 4), "is_event": {"precision": round(a, 4), "recall": round(b, 4), "f1": round(2 * a * b / (a + b), 4)}, "seconds": round(time.time() - t0, 1)}
json.dump(res, open(OUT / "int8_accuracy_published_test_splits.json", "w"), indent=1); print(json.dumps(res, indent=1))
