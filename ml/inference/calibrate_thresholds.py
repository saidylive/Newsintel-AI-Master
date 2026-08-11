#!/usr/bin/env python
"""Calibrate the relevance and event-type decision thresholds.

Both models emit probabilities; the registry turns those into decisions with a
threshold that ships *inside the bundle* (``relevance_threshold.json``,
``event_type_thresholds.json``). Without them serving silently falls back to
0.5, which is rarely the operating point you want on an imbalanced corpus.

This scores the held-out split with the **INT8 graph the serving path actually
loads** — not the PyTorch checkpoint — so the threshold is calibrated against
the quantised probabilities it will be compared with at run time.

The split is reproduced exactly as `notebooks/colab/colab_build_classifiers.ipynb`
made it (``train_test_split(test_size=0.2, random_state=0)``, stratified for
relevance, unstratified for the multi-label event types), so calibration only
ever sees rows the model was not trained on.

    python ml/inference/calibrate_thresholds.py            # calibrate + write
    python ml/inference/calibrate_thresholds.py --dry-run  # report only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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


# task -> (dataset parquet, how to pull labels out of it)
DATASETS = {
    "relevance": "data/distill/task1_relevance_dataset.parquet",
    "event_type": "data/distill/task2_eventtype_dataset.parquet",
}
EVENT_TYPES = ("accident", "disaster", "crime")


def score_texts(texts: list[str], onnx_dir: Path, max_length: int, batch_size: int,
                pair_first: list[str] | None = None) -> np.ndarray:
    """Run the INT8 graph over `texts`, returning raw logits.

    `pair_first` supplies the first segment for text-pair models; leave it None
    to encode each text on its own. Shared with ml.evaluation.eval_bundles so
    both paths score through exactly the same tokenisation and batching.
    """
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(onnx_dir), use_fast=True)
    sess = ort.InferenceSession(str(onnx_dir / "model_int8.onnx"), providers=["CPUExecutionProvider"])
    # Only animate on a terminal — the \r progress line turns into thousands of
    # useless lines when this runs under CI or a piped log.
    tty = sys.stderr.isatty()
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = (tok(pair_first[i : i + batch_size], chunk, return_tensors="np", truncation=True,
                   padding=True, max_length=max_length)
               if pair_first is not None else
               tok(chunk, return_tensors="np", truncation=True, padding=True, max_length=max_length))
        out.append(sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                   "attention_mask": enc["attention_mask"].astype(np.int64)})[0])
        if tty:
            print(f"\r  scored {min(i + batch_size, len(texts)):,}/{len(texts):,}",
                  end="", file=sys.stderr, flush=True)
    if tty:
        print(file=sys.stderr)
    return np.concatenate(out, axis=0)


def _best_threshold(probs: np.ndarray, truth: np.ndarray) -> tuple[float, dict]:
    """Sweep thresholds and keep the one with the best F1 on the positive class.

    Ties go to the higher threshold: at equal F1 the stricter gate passes less
    junk downstream, which is the failure mode that actually costs us here.
    """
    best = (0.5, -1.0, {})
    for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = probs >= thr
        tp = int((pred & (truth == 1)).sum())
        fp = int((pred & (truth == 0)).sum())
        fn = int((~pred & (truth == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 >= best[1]:
            best = (float(thr), f1, {"precision": round(prec, 4), "recall": round(rec, 4),
                                     "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn})
    return best[0], best[2]


def calibrate_relevance(root: Path, spec, batch_size: int) -> tuple[dict, dict]:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_parquet(root / DATASETS["relevance"])
    y = df["label"].to_numpy().astype(int)
    _, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0, stratify=y)
    texts = [df["text"].iloc[i] for i in te]
    truth = y[te]

    logits = score_texts(texts, root / "models" / "generic" / spec.onnx_dir, spec.max_length, batch_size)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (e / e.sum(axis=1, keepdims=True))[:, 1]          # softmax(logits)[1] == P(relevant)

    thr, metrics = _best_threshold(probs, truth)
    report = {"held_out_rows": len(te), "positives": int(truth.sum()), **metrics,
              "at_0.5": _fixed(probs, truth, 0.5)}
    return {"threshold": thr}, report


def calibrate_event_type(root: Path, spec, batch_size: int) -> tuple[dict, dict]:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_parquet(root / DATASETS["event_type"])
    Y = df[[f"has_{t}" for t in EVENT_TYPES]].to_numpy().astype(int)
    # multi_label=True in the notebook -> stratify=None
    _, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0)
    texts = [df["text"].iloc[i] for i in te]
    truth = Y[te]

    logits = score_texts(texts, root / "models" / "generic" / spec.onnx_dir, spec.max_length, batch_size)
    probs = 1.0 / (1.0 + np.exp(-logits))                     # per-label sigmoid

    thresholds, report = {}, {"held_out_rows": len(te), "per_label": {}}
    for i, label in enumerate(EVENT_TYPES):
        thr, metrics = _best_threshold(probs[:, i], truth[:, i])
        thresholds[label] = thr
        report["per_label"][label] = {"positives": int(truth[:, i].sum()), **metrics,
                                      "at_0.5": _fixed(probs[:, i], truth[:, i], 0.5)}
    return thresholds, report


def _fixed(probs: np.ndarray, truth: np.ndarray, thr: float) -> dict:
    """What the default 0.5 gate would have scored — the baseline we improve on."""
    pred = probs >= thr
    tp = int((pred & (truth == 1)).sum()); fp = int((pred & (truth == 0)).sum())
    fn = int((~pred & (truth == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}


def main() -> int:
    root = _root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from newsintel_staging.extract import registry as R

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=["relevance", "event_type"],
                    choices=["relevance", "event_type"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    fns = {"relevance": calibrate_relevance, "event_type": calibrate_event_type}
    rc = 0
    for name in args.models:
        spec = R.MODEL_SPECS[name]
        print(f"\n[{name}] calibrating on the held-out 20% …")
        try:
            thresholds, report = fns[name](root, spec, args.batch_size)
        except Exception as exc:
            print(f"  FAIL {type(exc).__name__}: {exc}")
            rc = 1
            continue

        print(f"  thresholds: {json.dumps(thresholds)}")
        print(f"  report    : {json.dumps(report)}")
        dest = root / "models" / "generic" / spec.threshold_file
        if args.dry_run:
            print(f"  DRY RUN — would write {dest}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(thresholds, indent=2) + "\n")
            print(f"  wrote     : {dest.relative_to(root)}")
    if not args.dry_run:
        print("\nRe-run `python ml/publishing/publish.py` to fold these into the manifests.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
