#!/usr/bin/env python
"""Benchmark the five models on CPU: PyTorch FP32 vs ONNX FP32 vs ONNX INT8.

Each checkpoint under ``models/generic`` is exported afresh (same exporter as
``export_onnx.py``) into ``models/benchmark_onnx/``, so the graphs always match
the weights being measured and the serving bundles are left alone. All three
backends then run on the same test split, machine and thread count, and report:

* speed: single-item latency (mean, median, p95) and batched throughput.
  Times cover the model forward pass only, not tokenisation.
* quality: each model's headline metric on the test split, plus how often the
  backend makes the same decision as PyTorch.
* size: bytes on disk.

Run after retraining, on the machine you want to quote:

    python ml/inference/benchmark_onnx.py
    python ml/inference/benchmark_onnx.py --models ner re --threads 2
    python ml/inference/benchmark_onnx.py --max-rows 500      # quicker, partial quality

Writes ``reports/generic/benchmark/onnx_benchmark.{json,csv}``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_CHECKOUT = Path(__file__).resolve().parents[2]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from ml.common.runlog import backup_files, read_jsonl  # noqa: E402
from ml.common.splits import file_sha256  # noqa: E402
from ml.inference.export_onnx import _MODEL_CLASS, _root, export_one  # noqa: E402

BACKENDS = ("pytorch_fp32", "onnx_fp32", "onnx_int8")


# --------------------------------------------------------------------------- #
# Test data: one (model input, gold) pair per row
# --------------------------------------------------------------------------- #
def test_file(root: Path, name: str) -> Path:
    if name in ("relevance", "event_type"):
        return root / "reports/generic/runs" / name / "test_predictions.jsonl"
    return root / "data/generic/processed" / f"{name}_test.jsonl"


def as_input(name: str, row: dict):
    """What the tokenizer receives, matching the training script for each model."""
    if name == "ner":
        return row["tokens"]
    if name == "re":
        return row["marked_text"]
    if name == "evidence":
        condition = (f"type: {row['target_type']} | target: {row['target']} | "
                     f"need: {row['target_description']} | event: {row.get('event_type', '')}")
        return (condition, row["sentence"])
    return row["text"]


def encode(name: str, tokenizer, inputs: list, max_length: int):
    kw = {"truncation": True, "max_length": max_length, "padding": True, "return_tensors": "np"}
    if name == "ner":
        return tokenizer(inputs, is_split_into_words=True, **kw)
    if name == "evidence":
        return tokenizer([a for a, _ in inputs], [b for _, b in inputs], **kw)
    return tokenizer(inputs, **kw)


# --------------------------------------------------------------------------- #
# Backends: each returns a function  (input_ids, attention_mask) -> logits
# --------------------------------------------------------------------------- #
def load_backend(backend: str, task: str, pt_dir: Path, onnx_dir: Path, threads: int):
    if backend == "pytorch_fp32":
        import torch
        import transformers

        torch.set_num_threads(threads)
        model = getattr(transformers, _MODEL_CLASS[task]).from_pretrained(str(pt_dir)).eval()

        def run(ids, mask):
            with torch.inference_mode():
                return model(input_ids=torch.from_numpy(ids),
                             attention_mask=torch.from_numpy(mask)).logits.numpy()

        return run, model

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    path = onnx_dir / ("model.onnx" if backend == "onnx_fp32" else "model_int8.onnx")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def run(ids, mask):
        return session.run(None, {"input_ids": ids, "attention_mask": mask})[0]

    return run, None


def _arrays(enc) -> tuple[np.ndarray, np.ndarray]:
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


# --------------------------------------------------------------------------- #
# Speed
# --------------------------------------------------------------------------- #
def measure_speed(name, run, tokenizer, inputs, max_length, batch_size, repeats, warmup) -> dict:
    single = [_arrays(encode(name, tokenizer, [x], max_length)) for x in inputs]
    batches = [_arrays(encode(name, tokenizer, inputs[i:i + batch_size], max_length))
               for i in range(0, len(inputs), batch_size)]
    for ids, mask in single[:warmup]:
        run(ids, mask)

    latencies = []
    for _ in range(repeats):
        for ids, mask in single:
            t0 = time.perf_counter()
            run(ids, mask)
            latencies.append((time.perf_counter() - t0) * 1000)

    throughput = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for ids, mask in batches:
            run(ids, mask)
        throughput.append(len(inputs) / (time.perf_counter() - t0))

    return {"latency_ms_mean": round(float(np.mean(latencies)), 3),
            "latency_ms_median": round(float(np.median(latencies)), 3),
            "latency_ms_p95": round(float(np.percentile(latencies, 95)), 3),
            "throughput_items_per_s": round(float(np.median(throughput)), 2),
            "mean_input_tokens": round(float(np.mean([m.sum() for _, m in single])), 1),
            "latency_samples": len(single), "repeats": repeats, "batch_size": batch_size}


# --------------------------------------------------------------------------- #
# Quality
# --------------------------------------------------------------------------- #
def predict(name, run, tokenizer, rows, max_length, batch_size, thresholds, labels) -> list:
    """One decision per row: class, label vector, tag list or (probability, class)."""
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        enc = encode(name, tokenizer, [as_input(name, r) for r in chunk], max_length)
        logits = run(*_arrays(enc))
        if name == "ner":
            for i in range(len(chunk)):
                seen, tags, gold = set(), [], []
                for position, word in enumerate(enc.word_ids(batch_index=i)):
                    if word is None or word in seen:
                        continue
                    seen.add(word)
                    tags.append(labels[int(logits[i, position].argmax())])
                    gold.append(chunk[i]["tags"][word])
                out.append((tags, gold))
            continue
        if name == "event_type":
            probs = 1.0 / (1.0 + np.exp(-logits))
            cut = np.array([thresholds.get(label, 0.5) for label in labels])
            out += [(p >= cut).astype(int).tolist() for p in probs]
            continue
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        if name == "relevance":
            out += [int(p >= thresholds.get("threshold", 0.5)) for p in probs[:, 1]]
        elif name == "evidence":
            out += [(float(p), int(p >= 0.5)) for p in probs[:, 1]]
        else:
            out += [labels[int(i)] for i in probs.argmax(axis=1)]
    return out


def quality(name: str, rows: list[dict], preds: list) -> dict:
    from sklearn.metrics import f1_score

    if name == "relevance":
        return {"f1": float(f1_score([r["gold"] for r in rows], preds, zero_division=0))}
    if name == "event_type":
        return {"macro_f1": float(f1_score(np.array([r["gold"] for r in rows]), np.array(preds),
                                           average="macro", zero_division=0))}
    if name == "re":
        return {"macro_f1": float(f1_score([r["relation"] for r in rows], preds,
                                           average="macro", zero_division=0))}
    if name == "ner":
        from seqeval.metrics import f1_score as entity_f1

        return {"entity_f1": float(entity_f1([g for _, g in preds], [p for p, _ in preds],
                                             zero_division=0))}

    groups = defaultdict(list)  # same grouping as the training script's ranking metrics
    for row, (prob, _) in zip(rows, preds):
        groups[(row["document_id"], row["target_type"], row["target"])].append((prob, row["label"]))
    hits = []
    for group in groups.values():
        if len(group) >= 2 and any(label for _, label in group):
            hits.append(max(group, key=lambda pair: pair[0])[1])
    return {"f1": float(f1_score([r["label"] for r in rows], [c for _, c in preds], zero_division=0)),
            "recall_at_1": float(np.mean(hits)) if hits else None, "ranking_groups": len(hits)}


def agreement(name: str, preds: list, reference: list) -> float:
    """Share of decisions (words, for NER) identical to the PyTorch ones."""
    if name == "ner":
        pairs = [(a, b) for (p, _), (q, _) in zip(preds, reference) for a, b in zip(p, q)]
    elif name == "evidence":
        pairs = [(p[1], q[1]) for p, q in zip(preds, reference)]
    else:
        pairs = list(zip(preds, reference))
    return round(sum(a == b for a, b in pairs) / max(1, len(pairs)), 6)


# --------------------------------------------------------------------------- #
def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _environment(root: Path, threads: int) -> dict:
    import onnxruntime
    import torch
    import transformers

    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    return {"created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cpu": _cpu_name(), "logical_cpus": os.cpu_count(), "threads": threads,
            "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
            "transformers": transformers.__version__, "git_commit": commit or None}


def _weights_bytes(backend: str, pt_dir: Path, onnx_dir: Path) -> int:
    if backend == "pytorch_fp32":
        files = [*pt_dir.glob("*.safetensors"), *pt_dir.glob("pytorch_model*.bin")]
    else:
        stem = "model.onnx" if backend == "onnx_fp32" else "model_int8.onnx"
        files = list(onnx_dir.glob(stem + "*"))  # includes an external .data file
    return sum(p.stat().st_size for p in files)


def benchmark_one(spec, root: Path, args) -> dict:
    from transformers import AutoTokenizer

    name = spec.name
    models_root = root / "models" / "generic"
    pt_dir = models_root / spec.pytorch_dir
    data_path = test_file(root, name)
    for required in (pt_dir / "config.json", data_path):
        if not required.exists():
            raise FileNotFoundError(f"{required} — train this model first")

    onnx_dir = root / "models" / "benchmark_onnx" / name
    exported = export_one(replace(spec, onnx_dir=str(onnx_dir.resolve())), models_root)
    if exported["status"] != "OK" or not (onnx_dir / "model_int8.onnx").exists():
        raise RuntimeError(f"export failed: {exported['detail']}")

    tokenizer = AutoTokenizer.from_pretrained(str(pt_dir), use_fast=True)
    config = json.loads((pt_dir / "config.json").read_text())
    labels = list(spec.labels or [])
    if not labels:
        labels = [config["id2label"][k] for k in sorted(config["id2label"], key=int)]
    thresholds = {}
    if spec.threshold_file and (models_root / spec.threshold_file).exists():
        thresholds = json.loads((models_root / spec.threshold_file).read_text())
    # The length the model was trained with, if the run recorded it.
    run_json = root / "reports/generic/runs" / name / "run.json"
    max_length = spec.max_length
    if run_json.exists():
        max_length = json.loads(run_json.read_text())["config"].get("max_length", max_length)

    rows = read_jsonl(data_path)
    sample = [as_input(name, r) for r in
              random.Random(13).sample(rows, min(args.latency_samples, len(rows)))]
    scored = rows[:args.max_rows] if args.max_rows else rows

    result = {"max_length": max_length, "test_file": data_path.name,
              "test_file_sha256": file_sha256(data_path), "test_rows": len(rows),
              "quality_rows": len(scored), "backends": {}}
    reference = None
    for backend in BACKENDS:
        run, model = load_backend(backend, spec.task, pt_dir, onnx_dir, args.threads)
        if model is not None:
            result["parameters"] = sum(p.numel() for p in model.parameters())
        entry = measure_speed(name, run, tokenizer, sample, max_length,
                              args.batch_size, args.repeats, args.warmup)
        preds = predict(name, run, tokenizer, scored, max_length, args.batch_size,
                        thresholds, labels)
        reference = preds if reference is None else reference
        entry["quality"] = quality(name, scored, preds)
        entry["agreement_with_pytorch"] = agreement(name, preds, reference)
        entry["weights_bytes"] = _weights_bytes(backend, pt_dir, onnx_dir)
        result["backends"][backend] = entry
        print(f"  {backend:<13} median {entry['latency_ms_median']:>9.2f} ms  "
              f"{entry['throughput_items_per_s']:>8.1f} items/s  "
              f"{entry['weights_bytes'] / 1e6:>7.0f} MB  {entry['quality']}")
        del run, model
    return result


def _write_csv(path: Path, results: dict) -> None:
    rows = []
    for name, result in results.items():
        for backend, entry in result.get("backends", {}).items():
            flat = {"model": name, "backend": backend,
                    **{k: v for k, v in entry.items() if k != "quality"},
                    **{f"quality_{k}": v for k, v in entry["quality"].items()}}
            rows.append(flat)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    from newsintel_staging.extract import registry as R

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(R.MODEL_SPECS), choices=list(R.MODEL_SPECS))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--latency-samples", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=None,
                    help="cap the test rows used for quality (default: all)")
    args = ap.parse_args()

    root = _root()
    out = root / "reports" / "generic" / "benchmark"
    backup_files(out, ("onnx_benchmark.*",))
    out.mkdir(parents=True, exist_ok=True)

    report = {"environment": _environment(root, args.threads), "models": {}}
    failed = 0
    for name in args.models:
        print(f"\n[{name}]")
        try:
            report["models"][name] = benchmark_one(R.MODEL_SPECS[name], root, args)
        except Exception as exc:
            failed += 1
            report["models"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  FAIL {type(exc).__name__}: {exc}")
        # Saved after every model, so a disconnect keeps what has finished.
        (out / "onnx_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        _write_csv(out / "onnx_benchmark.csv", report["models"])

    print(f"\nbenchmark, wrote {out}: {len(args.models) - failed} of {len(args.models)} models")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
