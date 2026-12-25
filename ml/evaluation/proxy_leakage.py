#!/usr/bin/env python
"""CPU proxy experiment: how much does the split design change a model's test score?

XLM-R retraining needs a GPU. This script instead trains the SAME cheap,
fully deterministic classifier on two different split versions of a dataset and
evaluates each on its own test partition. The difference between the two scores
isolates the effect of the evaluation design (duplicates / shared sentences /
pooled external partitions) for a model family that is identical in both runs.
It is NOT a substitute for retraining the published XLM-R models and its
absolute numbers must never be quoted as NewsIntel model performance.

    python -m ml.evaluation.proxy_leakage --task re  --splits DIR --label original --out out.json
    python -m ml.evaluation.proxy_leakage --task ner --splits DIR --label v3       --out out.json

``DIR`` contains ``{ner|re}_{train,valid,test}.jsonl`` (the original files, or
the v3 files from ``ml.data_splits.materialize``).

* RE proxy: TF-IDF (word 1-2 grams over ``marked_text`` with markers kept) +
  head/tail entity-type tokens -> LinearSVC.
* NER proxy: per-token hashed context features (word, lower, affixes, shape,
  neighbours) -> SGD logistic classifier -> BIO spans.
* Confidence intervals: weighted (multinomial) bootstrap over GROUPS, where a
  group is the normalised sentence (all pairs/duplicates of one sentence are
  resampled together), 1000 resamples, seeded.
* Also reports the score restricted to test rows that do NOT occur in training
  (sentence-level), i.e. the leakage-free subset of that test partition.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"[^\w\u0980-\u09FF]+", " ", s).strip()


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def _weights(groups: np.ndarray, n_boot: int, seed: int):
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))
        yield w[inv].astype(float)


def _ci(vals):
    v = np.asarray(vals)
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


# ------------------------------------------------------------------ RE
def run_re(sp: Path, n_boot: int, seed: int) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    tr, va, te = (_jsonl(sp / f"re_{k}.jsonl") for k in ("train", "valid", "test"))
    l2i = json.load(open(sp / "re_label2id.json"))
    txt = lambda r: f"{r['marked_text']} HT_{r['head_type']} TT_{r['tail_type']}"
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\[/?E[12]\]|\b\w+\b")
    X = vec.fit_transform([txt(r) for r in tr]); y = np.array([l2i[r["relation"]] for r in tr])
    clf = LinearSVC(C=1.0, class_weight=None, random_state=seed).fit(X, y)
    def score(rows):
        Xs = vec.transform([txt(r) for r in rows]); return np.array([l2i[r["relation"]] for r in rows]), clf.predict(Xs)
    yt, pt = score(te); K = len(l2i)
    def metrics(y_, p_, w=None):
        w = np.ones(len(y_)) if w is None else w
        cm = np.bincount(y_ * K + p_, weights=w, minlength=K * K).reshape(K, K)
        tp = np.diag(cm); sup = cm.sum(1); pred = cm.sum(0)
        present = (sup > 0) | (pred > 0)
        f1 = np.where(2 * tp + (pred - tp) + (sup - tp) > 0, 2 * tp / np.maximum(2 * tp + (pred - tp) + (sup - tp), 1e-12), 0)
        return {"accuracy": float(tp.sum() / w.sum()), "macro_f1_present_classes": float(f1[present].mean()), "macro_f1_supported_classes": float(f1[sup > 0].mean())}
    base = metrics(yt, pt)
    groups = np.array([_norm(r["text"]) for r in te]); boots = defaultdict(list)
    for w in _weights(groups, n_boot, seed):
        m = metrics(yt, pt, w)
        for k, v in m.items(): boots[k].append(v)
    train_sent = {_norm(r["text"]) for r in tr}
    leak = np.array([g in train_sent for g in groups])
    out = {"n_train": len(tr), "n_valid": len(va), "n_test": len(te), "test_rows_sentence_in_train": int(leak.sum()), "test_rows_sentence_in_train_rate": round(float(leak.mean()), 4),
           "test_unique_sentences": int(len(set(groups))), "test_all": {**{k: round(v, 4) for k, v in base.items()}, "ci95": {k: _ci(v) for k, v in boots.items()}},
           "classes_with_test_support": int((np.bincount(yt, minlength=K) > 0).sum())}
    if (~leak).sum() >= 50:
        out["test_unseen_sentences_only"] = {"n": int((~leak).sum()), **{k: round(v, 4) for k, v in metrics(yt[~leak], pt[~leak]).items()}}
    if leak.sum() >= 50:
        out["test_seen_sentences_only"] = {"n": int(leak.sum()), **{k: round(v, 4) for k, v in metrics(yt[leak], pt[leak]).items()}}
    return out


# ------------------------------------------------------------------ NER
def _spans(tags):
    out, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                out.add((start, i, typ)); start, typ = None, None
            if t.startswith(("B-", "I-")):
                start, typ = i, t[2:]
    return out


def _shape(w):
    s = re.sub(r"[A-Z]", "A", w); s = re.sub(r"[a-z]", "a", s); s = re.sub(r"\d", "0", s); s = re.sub(r"[\u0980-\u09FF]", "b", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def _feats(tokens, i):
    w = tokens[i]; lw = w.casefold(); f = [f"w={lw}", f"s3={lw[-3:]}", f"s2={lw[-2:]}", f"s1={lw[-1:]}", f"p2={lw[:2]}", f"p3={lw[:3]}", f"sh={_shape(w)}", f"len={min(len(w), 12)}",
                                            f"up={w[:1].isupper()}", f"dig={any(c.isdigit() for c in w)}"]
    for d in (-2, -1, 1, 2):
        j = i + d; f.append(f"w{d}={tokens[j].casefold() if 0 <= j < len(tokens) else '<pad>'}")
    f.append(f"sh-1={_shape(tokens[i-1]) if i > 0 else '<s>'}"); f.append(f"sh+1={_shape(tokens[i+1]) if i + 1 < len(tokens) else '</s>'}")
    return f


def run_ner(sp: Path, n_boot: int, seed: int) -> dict:
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import SGDClassifier
    tr, va, te = (_jsonl(sp / f"ner_{k}.jsonl") for k in ("train", "valid", "test"))
    l2i = json.load(open(sp / "ner_label2id.json")); i2l = {v: k for k, v in l2i.items()}
    hasher = FeatureHasher(n_features=2 ** 20, input_type="string", alternate_sign=False)
    def mat(rows):
        feats = [_feats(r["tokens"], i) for r in rows for i in range(len(r["tokens"]))]
        return hasher.transform(feats)
    X = mat(tr); y = np.array([l2i[t] for r in tr for t in r["tags"]])
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=12, tol=None, random_state=seed, n_jobs=4).fit(X, y)
    pred = clf.predict(mat(te)); pos = 0; tp = np.zeros(len(te)); fp = np.zeros(len(te)); fn = np.zeros(len(te)); ent = np.zeros(len(te))
    for k, r in enumerate(te):
        n = len(r["tokens"]); pt = [i2l[int(p)] for p in pred[pos:pos + n]]; pos += n
        g, p = _spans(r["tags"]), _spans(pt); tp[k] = len(g & p); fp[k] = len(p - g); fn[k] = len(g - p); ent[k] = len(g)
    def f1(w=None):
        w = np.ones(len(te)) if w is None else w; a, b, c = (tp * w).sum(), (fp * w).sum(), (fn * w).sum()
        pr = a / max(a + b, 1e-12); rc = a / max(a + c, 1e-12); return {"precision": float(pr), "recall": float(rc), "f1": float(2 * pr * rc / max(pr + rc, 1e-12))}
    base = f1(); groups = np.array([_norm(" ".join(r["tokens"])) for r in te]); boots = defaultdict(list)
    for w in _weights(groups, n_boot, seed):
        for k, v in f1(w).items(): boots[k].append(v)
    train_seq = {_norm(" ".join(r["tokens"])) for r in tr}; leak = np.array([g in train_seq for g in groups])
    def sub(mask):
        a, b, c = tp[mask].sum(), fp[mask].sum(), fn[mask].sum(); pr = a / max(a + b, 1e-12); rc = a / max(a + c, 1e-12)
        return {"sentences": int(mask.sum()), "gold_entities": int(ent[mask].sum()), "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(2 * pr * rc / max(pr + rc, 1e-12)), 4)}
    by_src = {}
    for s in sorted({r.get("source", "?") for r in te}):
        m = np.array([r.get("source") == s for r in te]); by_src[s] = sub(m)
    by_lang = {l: sub(np.array([r.get("lang") == l for r in te])) for l in sorted({r.get("lang", "?") for r in te})}
    out = {"n_train_sentences": len(tr), "n_valid_sentences": len(va), "n_test_sentences": len(te), "test_sentences_identical_to_train": int(leak.sum()),
           "test_sentences_identical_to_train_rate": round(float(leak.mean()), 4), "test_all": {**{k: round(v, 4) for k, v in base.items()}, "ci95": {k: _ci(v) for k, v in boots.items()}},
           "test_duplicate_sentences_only": sub(leak) if leak.sum() else None, "test_unseen_sentences_only": sub(~leak), "by_source": by_src, "by_language": by_lang}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("ner", "re"), required=True); ap.add_argument("--splits", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--bootstrap", type=int, default=1000); ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    res = (run_re if a.task == "re" else run_ner)(Path(a.splits), a.bootstrap, a.seed)
    res = {"task": a.task, "split_version": a.label, "model": "CPU proxy (NOT XLM-R)", "seed": a.seed, "bootstrap_resamples": a.bootstrap, "grouping_for_ci": "normalised sentence", **res}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n"); print(json.dumps(res, indent=1)[:2500]); return 0


if __name__ == "__main__":
    raise SystemExit(main())
