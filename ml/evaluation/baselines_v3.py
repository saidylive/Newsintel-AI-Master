#!/usr/bin/env python
"""Cheap baselines on the ORIGINAL (lineage-A) and the leakage-controlled v3 partitions (preprint v0.3, Phase C).

Runs, per partition version and with the same code path:
  relevance   : keyword rule baseline; TF-IDF + logistic regression (threshold chosen on VALID, test scored once)
  event type  : keyword rule baseline per type; TF-IDF + one-vs-rest LR (per-label thresholds chosen on VALID)
  evidence    : BM25 retrieval; sentence-only classifier; target-conditioned classifier (ml.evaluation.baselines)

Input roots (PRIVATE, contain text):
  --private   <dir>/splits_v3/{relevance,event_type,evidence}/{train,valid,test}.jsonl  (ml.data_splits output)
  --intake    <dir> holding data/staging/{03_pass1_results,02_cleaned_articles}.parquet and
              data/generic/processed/evidence_{train,valid,test}.jsonl  (original partitions)
Outputs a JSON with metrics + grouped-bootstrap CIs (no text). Historical lineage-B baselines (MiniLM + LR on the
distill splits) are NOT recomputed here and must not be compared with these numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluation.baselines import (RuleBasedDetector, bootstrap_ci, detect_language, evaluate_evidence_retrieval, f1_stat,
                                     fit_evidence_classifiers, prf_counts)

SEED = 13
TYPES = ("accident", "disaster", "crime")


def _jsonl(p):
    return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")])


def original_articles(intake: Path):
    """Reconstruct the lineage-A relevance / event-type partitions exactly as ml/training does (seed 13)."""
    import pyarrow.parquet as pq
    from sklearn.model_selection import train_test_split
    p1 = pd.read_parquet(intake / "data/staging/03_pass1_results.parquet")
    need = set(p1.article_id); text = {}
    for b in pq.ParquetFile(intake / "data/staging/02_cleaned_articles.parquet").iter_batches(batch_size=50000, columns=["article_id", "title", "body", "language"]):
        d = b.to_pandas(); d = d[d.article_id.isin(need)]
        for r in d.itertuples(): text.setdefault(r.article_id, (f"{r.title or ''}\n{r.body or ''}".strip(), r.language))
    p1["text"] = p1.article_id.map(lambda a: text[a][0]); p1["language"] = p1.article_id.map(lambda a: text[a][1])
    # relevance
    y = (~p1.no_event.values).astype(int); idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y); va, te = train_test_split(tmp, test_size=0.5, random_state=SEED, stratify=y[tmp])
    rel = {k: p1.iloc[i].assign(relevant=y[i]).reset_index(drop=True) for k, i in (("train", tr), ("valid", va), ("test", te))}
    # event type (same logic as train_event_classifier.py)
    F = ["has_accident", "has_disaster", "has_crime"]; p1["is_target"] = p1[F].any(axis=1); kept = p1[p1.no_event | p1.is_target].reset_index(drop=True); ye = kept[F].astype(int).to_numpy()
    combo = ["".join(map(str, r)) for r in ye]; cnt = pd.Series(combo).value_counts(); strat = [c if cnt[c] >= 4 else "rare" for c in combo]
    ie = np.arange(len(kept)); a, tmp2 = train_test_split(ie, test_size=0.2, random_state=SEED, stratify=strat)
    st = [strat[i] for i in tmp2]; vc = pd.Series(st).value_counts(); st = [c if vc[c] >= 2 else "rare" for c in st]; b, c = train_test_split(tmp2, test_size=0.5, random_state=SEED, stratify=st)
    ev = {k: kept.iloc[i].reset_index(drop=True) for k, i in (("train", a), ("valid", b), ("test", c))}
    return rel, ev


def v3_articles(private: Path):
    rel = {k: _jsonl(private / "relevance" / f"{k}.jsonl") for k in ("train", "valid", "test")}
    ev = {k: _jsonl(private / "event_type" / f"{k}.jsonl") for k in ("train", "valid", "test")}
    return rel, ev


def _best_threshold(p, y):
    best, bt = -1, 0.5
    for t in np.unique(np.round(np.quantile(p, np.linspace(0.02, 0.98, 97)), 4)):
        s = prf_counts(p >= t, y)["f1"]["value"]
        if s is not None and s > best: best, bt = s, float(t)
    return bt


def _block(pred, truth, groups, langs):
    d = prf_counts(pred, truth); d["f1_ci95"] = bootstrap_ci(f1_stat(pred, truth), len(truth), n_boot=1000, seed=SEED, groups=groups)
    d["by_language"] = {l: prf_counts(pred[np.array(langs) == l], truth[np.array(langs) == l]) for l in sorted(set(langs)) if (np.array(langs) == l).sum() >= 20}
    return d


def article_baselines(rel, ev, label):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    out = {"version": label, "relevance": {}, "event_type": {}}
    ytr, yva, yte = (rel[k]["relevant"].to_numpy().astype(int) for k in ("train", "valid", "test"))
    langs = [detect_language(t) for t in rel["test"].text]; grp = rel["test"].article_id.astype(str).to_numpy()
    det = RuleBasedDetector(); sc = det.score_frame(list(rel["test"].text))
    out["relevance"]["sizes"] = {k: int(len(v)) for k, v in rel.items()}; out["relevance"]["test_positive_rate"] = round(float(yte.mean()), 4)
    out["relevance"]["rule_keyword"] = _block(sc["any"] >= 1, yte, grp, langs)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True); Xtr = vec.fit_transform(rel["train"].text)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(Xtr, ytr)
    pva = clf.predict_proba(vec.transform(rel["valid"].text))[:, 1]; thr = _best_threshold(pva, yva); pte = clf.predict_proba(vec.transform(rel["test"].text))[:, 1]
    out["relevance"]["tfidf_lr"] = {"threshold_selected_on_valid": round(thr, 4), **_block(pte >= thr, yte, grp, langs)}
    # event type
    F = ["has_accident", "has_disaster", "has_crime"]
    Ytr, Yva, Yte = (ev[k][F].to_numpy().astype(int) for k in ("train", "valid", "test")); grp2 = ev["test"].article_id.astype(str).to_numpy(); langs2 = [detect_language(t) for t in ev["test"].text]
    sc2 = det.score_frame(list(ev["test"].text)); res_r = {}; res_m = {}
    vec2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True); X2 = vec2.fit_transform(ev["train"].text); Xv = vec2.transform(ev["valid"].text); Xt = vec2.transform(ev["test"].text)
    for i, t in enumerate(TYPES):
        res_r[t] = _block(sc2[t] >= 1, Yte[:, i], grp2, langs2)
        m = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(X2, Ytr[:, i]); thr_i = _best_threshold(m.predict_proba(Xv)[:, 1], Yva[:, i])
        res_m[t] = {"threshold_selected_on_valid": round(thr_i, 4), **_block(m.predict_proba(Xt)[:, 1] >= thr_i, Yte[:, i], grp2, langs2)}
    mac = lambda r: round(float(np.mean([(r[t]["f1"]["value"] or 0.0) for t in TYPES])), 4)
    out["event_type"] = {"sizes": {k: int(len(v)) for k, v in ev.items()}, "rule_keyword": {"per_type": res_r, "macro_f1": mac(res_r)}, "tfidf_lr": {"per_type": res_m, "macro_f1": mac(res_m)}}
    return out


def evidence_baselines(df_tr, df_va, df_te, label):
    df = pd.concat([df_tr.assign(_s="train"), df_va.assign(_s="valid"), df_te.assign(_s="test")], ignore_index=True)
    tr, te = np.where(df._s == "train")[0], np.where(df._s == "test")[0]
    out = {"version": label, "sizes": {"train": int(len(tr)), "valid": int((df._s == "valid").sum()), "test": int(len(te))}}
    test = df[df._s == "test"].reset_index(drop=True)
    for scope, d in (("all", test), ("newsintel", test[test.source == "newsintel"].reset_index(drop=True))):
        if len(d):
            r = evaluate_evidence_retrieval(d, group_col="document_id", query_col="target", n_boot=500, seed=SEED)
            out[f"bm25_{scope}"] = {k: v for k, v in r.items() if not k.startswith("_")}
    fc = fit_evidence_classifiers(df, train_idx=tr, test_idx=te, group_col="document_id", target_col="target", target_type_col="target_type", seed=SEED, n_boot=300)
    out["classifiers_all_test"] = {k: v for k, v in fc.items() if not k.startswith("_")}
    news_te = te[(df.source.to_numpy()[te] == "newsintel")]
    fc2 = fit_evidence_classifiers(df, train_idx=tr, test_idx=news_te, group_col="document_id", target_col="target", target_type_col="target_type", seed=SEED, n_boot=300)
    out["classifiers_newsintel_test"] = {k: v for k, v in fc2.items() if not k.startswith("_")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--private", required=True); ap.add_argument("--intake", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=["articles", "evidence"])
    a = ap.parse_args(argv); private, intake = Path(a.private) / "splits_v3", Path(a.intake); res = {"seed": SEED, "note": "CPU baselines; NOT the published XLM-R models; lineage-B (MiniLM+LR) results are separate and not comparable"}
    if "articles" in a.only:
        r0, e0 = original_articles(intake); res["articles_original"] = article_baselines(r0, e0, "original(lineage A reconstructed)")
        r3, e3 = v3_articles(private); res["articles_v3"] = article_baselines(r3, e3, "v3 grouped split")
    if "evidence" in a.only:
        P = intake / "data/generic/processed"
        o = {k: _jsonl(P / f"evidence_{k}.jsonl") for k in ("train", "valid", "test")}; res["evidence_original"] = evidence_baselines(o["train"], o["valid"], o["test"], "original")
        v = {k: _jsonl(private / "evidence" / f"{k}.jsonl") for k in ("train", "valid", "test")}; res["evidence_v3"] = evidence_baselines(v["train"], v["valid"], v["test"], "v3")
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n"); print("wrote", a.out); return 0


if __name__ == "__main__":
    raise SystemExit(main())
