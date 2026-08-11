#!/usr/bin/env python
"""Score the distilled bundles on their held-out splits into reports/generic/.

The publisher embeds ``reports/generic/<metrics_file>`` into each model card;
without it the card says "metrics: MISSING". This produces those files for the
three classifiers that never had them, and forwards the training-time numbers
for NER/RE, which do.

Two things make these numbers honest rather than decorative:

* **The graph that ships is the graph that is scored.** Everything runs through
  ``model_int8.onnx``, so the reported figures describe the quantised model a
  serving process actually loads, not the FP32 checkpoint it came from.
* **The split is the training split.** Each held-out set is reconstructed the
  way ``notebooks/colab/colab_build_classifiers.ipynb`` built it, so no row here
  was trained on — ``train_test_split(test_size=0.2, random_state=0)``,
  stratified for relevance, unstratified for the multi-label event types, and
  ``GroupShuffleSplit`` over ``article_id`` for evidence, whose sentences would
  otherwise leak between splits through their parent article.

Classifier metrics are reported **at the calibrated threshold** in the bundle
(``ml/inference/calibrate_thresholds.py``), falling back to 0.5, so the card
describes the operating point that is actually served.

    python ml/evaluation/eval_bundles.py             # score + write
    python ml/evaluation/eval_bundles.py --dry-run   # report only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def _root() -> Path:
    env = os.environ.get("NEWSINTEL_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "newsintel_staging").is_dir():
            return parent
    return here.parents[2]


EVENT_TYPES = ("accident", "disaster", "crime")
BASE_MODEL = "xlm-roberta-base"


def _prf(probs: np.ndarray, truth: np.ndarray, thr: float) -> dict:
    pred = probs >= thr
    tp = int((pred & (truth == 1)).sum())
    fp = int((pred & (truth == 0)).sum())
    fn = int((~pred & (truth == 1)).sum())
    tn = int((~pred & (truth == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "accuracy": round((tp + tn) / max(len(truth), 1), 4),
            "support_positive": int(truth.sum()),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def _thresholds(root: Path, spec) -> dict | None:
    if not spec.threshold_file:
        return None
    p = root / "models" / "generic" / spec.threshold_file
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _onnx_dir(root: Path, spec) -> Path:
    return root / "models" / "generic" / spec.onnx_dir


def eval_relevance(root: Path, spec, batch_size: int, max_rows: int | None) -> dict:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from ml.inference.calibrate_thresholds import score_texts

    df = pd.read_parquet(root / "data/distill/task1_relevance_dataset.parquet")
    y = df["label"].to_numpy().astype(int)
    _, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0, stratify=y)
    if max_rows:
        te = te[:max_rows]
    logits = score_texts([df["text"].iloc[i] for i in te], _onnx_dir(root, spec),
                         spec.max_length, batch_size)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (e / e.sum(axis=1, keepdims=True))[:, 1]
    thr = float((_thresholds(root, spec) or {}).get("threshold", 0.5))
    truth = y[te]
    return {"threshold": thr, "at_threshold": _prf(probs, truth, thr),
            "at_default_0.5": _prf(probs, truth, 0.5),
            "held_out_rows": int(len(te)),
            "split": "train_test_split(test_size=0.2, random_state=0, stratify=label)"}


def eval_event_type(root: Path, spec, batch_size: int, max_rows: int | None) -> dict:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from ml.inference.calibrate_thresholds import score_texts

    df = pd.read_parquet(root / "data/distill/task2_eventtype_dataset.parquet")
    Y = df[[f"has_{t}" for t in EVENT_TYPES]].to_numpy().astype(int)
    _, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0)
    if max_rows:
        te = te[:max_rows]
    logits = score_texts([df["text"].iloc[i] for i in te], _onnx_dir(root, spec),
                         spec.max_length, batch_size)
    probs = 1.0 / (1.0 + np.exp(-logits))
    thr_map = _thresholds(root, spec) or {}
    truth = Y[te]

    per_label, f1s = {}, []
    for i, label in enumerate(EVENT_TYPES):
        thr = float(thr_map.get(label, 0.5))
        m = _prf(probs[:, i], truth[:, i], thr)
        m["threshold"] = thr
        m["at_default_0.5"] = _prf(probs[:, i], truth[:, i], 0.5)
        per_label[label] = m
        f1s.append(m["f1"])

    # micro-F1 pools every (row, label) decision; macro averages the per-label F1s.
    flat_pred = np.column_stack([probs[:, i] >= float(thr_map.get(label, 0.5))
                                 for i, label in enumerate(EVENT_TYPES)])
    tp = int((flat_pred & (truth == 1)).sum())
    fp = int((flat_pred & (truth == 0)).sum())
    fn = int((~flat_pred & (truth == 1)).sum())
    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0
    return {"thresholds": {t: float(thr_map.get(t, 0.5)) for t in EVENT_TYPES},
            "micro_f1": round(2 * micro_p * micro_r / (micro_p + micro_r), 4) if micro_p + micro_r else 0.0,
            "macro_f1": round(float(np.mean(f1s)), 4),
            "per_label": per_label, "held_out_rows": int(len(te)),
            "split": "train_test_split(test_size=0.2, random_state=0)  # multi-label, unstratified"}


def eval_evidence(root: Path, spec, batch_size: int, max_rows: int | None) -> dict:
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit

    from ml.inference.calibrate_thresholds import score_texts

    df = pd.read_parquet(root / "data/distill/task3_evidence_dataset.parquet")
    y = df["label"].to_numpy().astype(int)
    _, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                 .split(np.arange(len(df)), y, df["article_id"].values))
    if max_rows:
        te = te[:max_rows]
    # Scored as a single sentence, which is how this checkpoint was trained
    # (colab_build_classifiers passes ev3.sentence, not a (target, sentence)
    # pair). The registry declares input_kind="text-pair"; feeding a pair here
    # measurably lowers F1, so the mismatch is recorded rather than reproduced.
    logits = score_texts([df["sentence"].iloc[i] for i in te], _onnx_dir(root, spec),
                         spec.max_length, batch_size)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (e / e.sum(axis=1, keepdims=True))[:, 1]
    truth = y[te]
    return {"threshold": 0.5, "at_threshold": _prf(probs, truth, 0.5),
            "held_out_rows": int(len(te)),
            "split": "GroupShuffleSplit(test_size=0.2, random_state=0, groups=article_id)",
            "input_kind_scored": "text",
            "note": ("Scored as a single sentence — how this checkpoint was trained. The "
                     "registry declares input_kind='text-pair'; that mismatch is real and "
                     "costs F1 at serving time. This model ranks candidate sentences, so "
                     "binary F1 at 0.5 understates its usefulness as a top-k ranker.")}


def forward_training_metrics(root: Path, spec) -> dict:
    """NER/RE were evaluated at training time; carry those numbers through."""
    src = root / "models" / "generic" / spec.pytorch_dir / "metrics.json"
    payload = json.loads(src.read_text())
    payload["source"] = "training-time evaluation (metrics.json in the checkpoint)"
    payload["note"] = ("Measured on the FP32 checkpoint during training, not on the INT8 "
                       "graph — carried through so the model card is not blank.")
    return payload


EVALUATORS = {"relevance": eval_relevance, "event_type": eval_event_type, "evidence": eval_evidence}


def main() -> int:
    root = _root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from newsintel_staging.extract import registry as R

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(R.MODEL_SPECS), choices=list(R.MODEL_SPECS))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-rows", type=int, default=None,
                    help="cap held-out rows per model (evidence is ~18k sentences)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    reports = root / "reports" / "generic"
    created = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rc = 0
    for name in args.models:
        spec = R.MODEL_SPECS[name]
        print(f"\n[{name}] {spec.metrics_file}")
        try:
            if name in EVALUATORS:
                body = EVALUATORS[name](root, spec, args.batch_size, args.max_rows)
                body["evaluated_on"] = "model_int8.onnx"
            else:
                body = forward_training_metrics(root, spec)
            payload = {"model": name, "task": spec.task, "base_model": BASE_MODEL,
                       "created_utc": created, **body}
        except Exception as exc:
            print(f"  FAIL {type(exc).__name__}: {exc}")
            rc = 1
            continue

        headline = (body.get("at_threshold") or {}).get("f1", body.get("macro_f1")
                                                        or body.get("test_macro_f1")
                                                        or body.get("test_span_f1"))
        print(f"  f1: {headline}   rows: {body.get('held_out_rows', 'n/a')}")
        if args.dry_run:
            print(f"  DRY RUN — would write {reports / spec.metrics_file}")
        else:
            reports.mkdir(parents=True, exist_ok=True)
            (reports / spec.metrics_file).write_text(json.dumps(payload, indent=2) + "\n")
            print(f"  wrote: reports/generic/{spec.metrics_file}")
    if not args.dry_run:
        print("\nRe-run `python ml/publishing/publish.py` to embed these in the model cards.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
