#!/usr/bin/env python
"""FP32 (PyTorch) vs dynamic-INT8 (ONNX Runtime) accuracy of the five PUBLISHED models on their ORIGINAL test sets.

For each task the same HF fast tokenizer feeds both backends, so any difference comes from the numeric graph only.
FP32 numbers double as a *reproduction check* of the published (training-time) metrics.

    python -m ml.evaluation.fp32_vs_int8 --task relevance --backend fp32 --root <R> --out out_dir
    python -m ml.evaluation.fp32_vs_int8 --task ner       --backend int8 --root <R> --out out_dir

``--root`` is the private Drive copy (``models/generic/*``, ``data/generic/processed/*``, ``data/staging/*``).
Predictions are stored as probabilities/labels only (no text). Original test sets (published lineage A):
relevance/event-type are reconstructed with the training scripts' seed-13 split of 03_pass1_results.parquet;
evidence/NER/RE use the original ``*_test.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BUNDLE = {"relevance": ("relevance/xlmr_relevance", "relevance/xlmr_relevance_onnx"), "event_type": ("event_type/xlmr_event_type", "event_type/xlmr_event_type_onnx"),
          "evidence": ("evidence/evidence_selector", "evidence/evidence_onnx"), "ner": ("ner/xlmr_generic_ner", "ner/xlmr_generic_ner_onnx"), "re": ("re/xlmr_generic_re", "re/xlmr_generic_re_onnx")}
MAXLEN = {"relevance": 256, "event_type": 256, "evidence": 192, "ner": 256, "re": 256}
REL_THR = 0.09816574305295944
ET_THR = {"accident": 0.675, "disaster": 0.75, "crime": 0.55}


def _articles(root: Path, task: str):
    import pandas as pd
    import pyarrow.parquet as pq
    from sklearn.model_selection import train_test_split
    p1 = pd.read_parquet(root / "data/staging/03_pass1_results.parquet")
    if task == "relevance":
        y = (~p1.no_event.values).astype(int); idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.2, random_state=13, stratify=y)
        va, te = train_test_split(tmp, test_size=0.5, random_state=13, stratify=y[tmp]); rows = p1.iloc[te].reset_index(drop=True); labels = y[te]
    else:
        F = ["has_accident", "has_disaster", "has_crime"]; p1["is_target"] = p1[F].any(axis=1); kept = p1[p1.no_event | p1.is_target].reset_index(drop=True); Y = kept[F].astype(int).to_numpy()
        combo = ["".join(map(str, r)) for r in Y]; cnt = __import__("pandas").Series(combo).value_counts(); strat = [c if cnt[c] >= 4 else "rare" for c in combo]
        ie = np.arange(len(kept)); a, tmp = train_test_split(ie, test_size=0.2, random_state=13, stratify=strat)
        st = [strat[i] for i in tmp]; vc = __import__("pandas").Series(st).value_counts(); st = [c if vc[c] >= 2 else "rare" for c in st]
        b, te = train_test_split(tmp, test_size=0.5, random_state=13, stratify=st); rows = kept.iloc[te].reset_index(drop=True); labels = Y[te]
    need = set(rows.article_id); text = {}
    for b_ in pq.ParquetFile(root / "data/staging/02_cleaned_articles.parquet").iter_batches(batch_size=50000, columns=["article_id", "title", "body"]):
        d = b_.to_pandas(); d = d[d.article_id.isin(need)]
        for r in d.itertuples(): text.setdefault(r.article_id, f"{r.title or ''}\n{r.body or ''}".strip())
    return [text[a] for a in rows.article_id], labels


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load_task(root: Path, task: str):
    P = root / "data/generic/processed"
    if task in ("relevance", "event_type"):
        return _articles(root, task)
    if task == "evidence":
        rows = _jsonl(P / "evidence_test.jsonl")
        a = [f"type: {r['target_type']} | target: {r['target']} | need: {r['target_description']} | event: {r.get('event_type', '')}" for r in rows]
        return list(zip(a, [r["sentence"] for r in rows])), np.array([r["label"] for r in rows])
    if task == "ner":
        rows = _jsonl(P / "ner_test.jsonl"); return [r["tokens"] for r in rows], [r["tags"] for r in rows]
    rows = _jsonl(P / "re_test.jsonl"); return [r["marked_text"] for r in rows], [r["relation"] for r in rows]


def _make_runner(root: Path, task: str, backend: str, threads: int):
    from transformers import AutoTokenizer
    tdir = root / "models/generic" / BUNDLE[task][0]
    tok = AutoTokenizer.from_pretrained(str(tdir))
    if backend == "fp32":
        import torch
        torch.set_num_threads(threads)
        from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification
        model = (AutoModelForTokenClassification if task == "ner" else AutoModelForSequenceClassification).from_pretrained(str(tdir)).eval()
        def run(enc):
            with torch.no_grad():
                return model(**{k: torch.as_tensor(v) for k, v in enc.items() if k in ("input_ids", "attention_mask")}).logits.numpy()
        meta = {"params": int(sum(p.numel() for p in model.parameters())), "id2label": {int(k): v for k, v in model.config.id2label.items()}}
    else:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(root / "models/generic" / BUNDLE[task][1] / "model_int8.onnx"), so, providers=["CPUExecutionProvider"]); names = {i.name for i in sess.get_inputs()}
        def run(enc):
            return sess.run(None, {k: v.astype(np.int64) for k, v in enc.items() if k in names})[0]
        import json as _j
        cfg = _j.load(open(tdir / "config.json")); meta = {"params": None, "id2label": {int(k): v for k, v in cfg.get("id2label", {}).items()}}
    return tok, run, meta


def infer(root: Path, task: str, backend: str, data, threads: int = 4, bs: int = 16):
    tok, run, meta = _make_runner(root, task, backend, threads); X = data
    n = len(X); order = np.argsort([len(x if isinstance(x, str) else (x[0] + x[1] if isinstance(x, tuple) else " ".join(x))) for x in X]); outs = [None] * n; t0 = time.time(); ml = MAXLEN[task]
    for s in range(0, n, bs):
        ix = order[s:s + bs]; batch = [X[i] for i in ix]
        if task == "ner":
            enc = tok(batch, is_split_into_words=True, truncation=True, max_length=ml, padding=True, return_tensors="np"); wids = [enc.word_ids(batch_index=k) for k in range(len(batch))]
        elif task == "evidence":
            enc = tok([a for a, _ in batch], [b for _, b in batch], truncation=True, max_length=ml, padding=True, return_tensors="np")
        else:
            enc = tok(batch, truncation=True, max_length=ml, padding=True, return_tensors="np")
        lg = run({k: np.asarray(v) for k, v in enc.items()})
        for k, i in enumerate(ix):
            if task == "ner":
                prev, rows = None, []
                for j, w in enumerate(wids[k]):
                    if w is not None and w != prev: rows.append(lg[k, j])
                    prev = w
                outs[i] = np.array(rows)
            else:
                outs[i] = lg[k]
    return outs, {"seconds": round(time.time() - t0, 1), "n": n, **meta}


def evaluate(task: str, outs, labels, meta):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    sig = lambda z: 1 / (1 + np.exp(-z)); sm = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)
    if task == "relevance":
        p = sm(np.stack(outs))[:, 1]; pred = p >= REL_THR; y = np.asarray(labels); tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum()); pr = tp / (tp + fp); rc = tp / (tp + fn)
        return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc), "roc_auc": float(roc_auc_score(y, p)), "tp": tp, "fp": fp, "fn": fn, "n": len(y)}, {"prob": p, "pred": pred.astype(int)}
    if task == "event_type":
        P = sig(np.stack(outs)); L = list(ET_THR); fired = np.column_stack([P[:, i] >= ET_THR[l] for i, l in enumerate(L)]); Y = np.asarray(labels); f1s = {}
        for i, l in enumerate(L):
            tp = int((fired[:, i] & (Y[:, i] == 1)).sum()); fp = int((fired[:, i] & (Y[:, i] == 0)).sum()); fn = int((~fired[:, i] & (Y[:, i] == 1)).sum()); f1s[l] = 2 * tp / max(2 * tp + fp + fn, 1)
        anyp = fired.any(1); anyt = Y.sum(1) > 0; tp = int((anyp & anyt).sum()); fp = int((anyp & ~anyt).sum()); fn = int((~anyp & anyt).sum())
        return {"macro_f1": float(np.mean(list(f1s.values()))), "per_label_f1": f1s, "is_event_f1": 2 * tp / (2 * tp + fp + fn), "n": len(Y)}, {"prob": P, "pred": fired.astype(int)}
    if task == "evidence":
        p = sm(np.stack(outs))[:, 1]; y = np.asarray(labels); pred = p >= 0.5; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        return {"f1": 2 * tp / (2 * tp + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn), "roc_auc": float(roc_auc_score(y, p)), "n": len(y)}, {"prob": p, "pred": pred.astype(int)}
    id2 = meta["id2label"]
    if task == "ner":
        from ml.training._span_metrics import f1_score as ef1, precision_score, recall_score
        gold, pred = [], []
        for o, tags in zip(outs, labels):
            m = min(len(o), len(tags)); gold.append(tags[:m]); pred.append([id2[int(k)] for k in o[:m].argmax(-1)])
        return {"entity_precision": precision_score(gold, pred), "entity_recall": recall_score(gold, pred), "entity_f1": ef1(gold, pred), "sentences": len(gold)}, {"pred": pred}
    L2I = {v: k for k, v in id2.items()}; y = np.array([L2I[r] for r in labels]); pr = np.stack(outs).argmax(-1)
    return {"accuracy": float(accuracy_score(y, pr)), "macro_f1_present_classes": float(f1_score(y, pr, average="macro", zero_division=0)), "n": len(y)}, {"pred": pr}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(BUNDLE), required=True); ap.add_argument("--backend", choices=("fp32", "int8"), required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--limit", type=int, default=None, help="smoke only (first N rows)")
    ap.add_argument("--subsample", type=int, default=None, help="seeded random subsample of N test rows (seed 13), identical for both backends")
    a = ap.parse_args(argv); root = Path(a.root); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, y = load_task(root, a.task)
    if a.limit: X, y = X[:a.limit], y[:a.limit]
    if a.subsample and a.subsample < len(X):
        sel = np.sort(np.random.default_rng(13).choice(len(X), a.subsample, replace=False)); X = [X[i] for i in sel]; y = [y[i] for i in sel] if not isinstance(y, np.ndarray) else y[sel]
    outs, meta = infer(root, a.task, a.backend, X, a.threads)
    m, pred = evaluate(a.task, outs, y, meta)
    res = {"task": a.task, "backend": a.backend, "test_set": "original (published lineage-A test split)", "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, "runtime": {k: v for k, v in meta.items() if k != "id2label"}, "threads": a.threads, "limit": a.limit, "subsample": a.subsample}
    (out / f"{a.task}_{a.backend}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez_compressed(out / f"{a.task}_{a.backend}_pred.npz", **{k: (np.asarray(v, dtype=object) if k == "pred" and a.task == "ner" else np.asarray(v)) for k, v in pred.items()}, allow_pickle=True)
    print(json.dumps(res, indent=1, default=float)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
