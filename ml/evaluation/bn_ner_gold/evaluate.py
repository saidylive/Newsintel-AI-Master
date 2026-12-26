"""Score a model prediction file against Bengali news NER HUMAN gold (hard refusal otherwise).

    python -m ml.evaluation.bn_ner_gold evaluate --gold gold.jsonl --predictions pred.jsonl [--key key_PRIVATE.json] \
        --bootstrap 1000 --seed 13 --report eval.json

Prediction rows: ``{"sentence_id": ..., "tags": [...]}`` (+ optional ``tokens`` which must equal the gold tokens).
Single frozen evaluation: freeze models and thresholds BEFORE opening gold; never tune on this set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.evaluation.bn_ner_gold.common import GOLD_PROVENANCE, LABEL_SET, read_jsonl, write_json
from ml.evaluation.bn_ner_gold.tools import bad_annotator_id
from ml.training._span_metrics import _counts, _prf


class Refused(Exception):
    pass


def check_gold(gold: list[dict]) -> None:
    if not gold:
        raise Refused("empty gold file")
    for r in gold:
        if r.get("label_provenance") != GOLD_PROVENANCE:
            raise Refused(f"{r.get('sentence_id')}: label_provenance is {r.get('label_provenance')!r}, not {GOLD_PROVENANCE!r}; "
                          "silver / weak / rule / public-benchmark / model labels are never scored as gold")
        ids = r.get("annotator_ids")
        if not ids or len(set(ids)) < 2 or any(bad_annotator_id(i) for i in ids):
            raise Refused(f"{r.get('sentence_id')}: gold needs >=2 distinct valid human annotator_ids (got {ids!r})")
        if any(t not in LABEL_SET for t in r["tags"]) or len(r["tags"]) != len(r["tokens"]):
            raise Refused(f"{r.get('sentence_id')}: gold tags invalid")


def evaluate(gold: list[dict], preds: list[dict], key: list[dict] | None = None, B: int = 1000, seed: int = 13) -> dict:
    check_gold(gold)
    pm = {}
    for p in preds:
        if p["sentence_id"] in pm:
            raise Refused(f"duplicate prediction for {p['sentence_id']}")
        pm[p["sentence_id"]] = p
    missing = [g["sentence_id"] for g in gold if g["sentence_id"] not in pm]
    if missing:
        raise Refused(f"{len(missing)} gold sentences have no prediction (e.g. {missing[:3]})")
    km = {k["sentence_id"]: k for k in (key or [])}
    types = sorted({t[2:] for g in gold for t in g["tags"] if t != "O"} | {t[2:] for p in pm.values() for t in p["tags"] if t != "O"})
    tix = {t: i for i, t in enumerate(types)}
    grp_ids, srcs = [], []
    for g in gold:
        k = km.get(g["sentence_id"], {})
        grp_ids.append(k.get("group_id", g["sentence_id"]))
        srcs.append(k.get("source", "all"))
    groups = sorted(set(grp_ids))
    gix = {g: i for i, g in enumerate(groups)}
    sources = sorted(set(srcs))
    T = max(len(types), 1)
    arr = np.zeros((len(groups), len(sources), T, 3))
    for g, grp, s in zip(gold, grp_ids, srcs):
        p = pm[g["sentence_id"]]
        if len(p["tags"]) != len(g["tokens"]) or ("tokens" in p and p["tokens"] != g["tokens"]):
            raise Refused(f"{g['sentence_id']}: prediction not token-aligned with gold")
        if any(t not in LABEL_SET for t in p["tags"]):
            raise Refused(f"{g['sentence_id']}: prediction has tags outside the 23-label schema")
        for t, (tp, fp, fn) in _counts([g["tags"]], [p["tags"]]).items():
            arr[gix[grp], sources.index(s), tix[t]] += (tp, fp, fn)

    def summarize(a):  # a: (S, T, 3) summed over groups
        tot = a.sum(axis=(0, 1))
        out = {"micro": _prf(*tot)[2]}
        for t, i in tix.items():
            out[t] = _prf(*a[:, i].sum(axis=0))[2]
        for si, s in enumerate(sources):
            out["src:" + s] = _prf(*a[si].sum(axis=0))[2]
        return out

    pt = summarize(arr.sum(axis=0))
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in pt}
    for _ in range(B):
        idx = rng.integers(0, len(groups), len(groups))
        s = summarize(arr[idx].sum(axis=0))
        for k, v in s.items():
            boots[k].append(v)
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()} if B else {}
    tot = arr.sum(axis=(0, 1))
    pr, rc, f1 = _prf(*tot.sum(axis=0))
    return {"status": "COMPUTED_ON_HUMAN_GOLD", "gold_provenance": GOLD_PROVENANCE, "n_sentences": len(gold),
            "n_bootstrap_groups": len(groups), "bootstrap": {"B": B, "seed": seed, "unit": "group_id from key" if key else "sentence (no key given)"},
            "micro": {"precision": pr, "recall": rc, "f1": f1, "f1_ci95": ci.get("micro")},
            "per_type": {t: {"precision": _prf(*arr[:, :, i].sum(axis=(0, 1)))[0], "recall": _prf(*arr[:, :, i].sum(axis=(0, 1)))[1],
                             "f1": pt[t], "f1_ci95": ci.get(t), "support": int(arr[:, :, i, 0].sum() + arr[:, :, i, 2].sum())} for t, i in tix.items()},
            "per_source": {s: {"f1": pt["src:" + s], "f1_ci95": ci.get("src:" + s)} for s in sources},
            "note": "unweighted; sentences are stratified samples, not a population estimate. Report per-source/per-type with CIs."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.bn_ner_gold evaluate")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--key")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    try:
        rep = evaluate(read_jsonl(a.gold), read_jsonl(a.predictions), json.loads(Path(a.key).read_text(encoding="utf-8")) if a.key else None,
                       a.bootstrap, a.seed)
    except Refused as e:
        print("REFUSED:", e)
        return 1
    write_json(a.report, rep)
    print(json.dumps(rep["micro"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
