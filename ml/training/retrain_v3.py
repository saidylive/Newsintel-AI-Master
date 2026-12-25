#!/usr/bin/env python
"""Leakage-controlled retraining of the NER and RE models (preprint v0.3).

Why a new script: ``train_ner.py`` / ``train_relation_extractor.py`` read the
ORIGINAL split files and write into ``models/generic/...``; retraining on the
revised (grouped, de-duplicated) splits must not overwrite those checkpoints.
This script keeps the original architecture and hyper-parameters
(xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max_length 256, seed 13, fp16
when CUDA is available, evaluation + checkpoint every epoch) and adds the
protocol the v0.3 audit requires:

* the configuration is FROZEN (written + hashed) before any training happens;
* the output directory must be new/empty (nothing is ever overwritten);
* the best checkpoint is chosen on the VALIDATION split only
  (NER: entity-level F1, RE: macro-F1 — same criteria as the originals);
* the TEST split is evaluated exactly once, after training; a ``TEST_LOCK`` file
  makes a second evaluation refuse to run;
* per-example test predictions are saved as labels + row indices only
  (no text), so they can be shared and joined to the private split files;
* hardware, runtime, memory and library versions are recorded.

    python -m ml.training.retrain_v3 --task ner --splits <dir> --out <new dir>
    python -m ml.training.retrain_v3 --task re  --splits <dir> --out <new dir>

``<dir>`` holds ``ner_{train,valid,test}.jsonl`` + ``ner_{label2id,id2label}.json``
(or the ``re_`` equivalents) as produced by ``ml.data_splits.materialize``.
``--tiny`` builds a randomly initialised miniature XLM-R (smoke test only: it
proves the code path runs; its numbers are NOT results).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

DEFAULTS = {"model_name": "xlm-roberta-base", "epochs": 2, "batch_size": 16, "lr": 2e-5, "max_length": 256, "seed": 13}
MARKERS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor()}
    for m in ("torch", "transformers", "datasets", "numpy", "sklearn", "accelerate"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def _hardware(torch) -> dict:
    hw = {"cuda_available": bool(torch.cuda.is_available()), "cpu_count": os.cpu_count()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        hw.update({"gpu_name": p.name, "gpu_total_memory_gb": round(p.total_memory / 1e9, 2), "cuda": torch.version.cuda})
    try:
        import resource
        hw["host_peak_rss_mb_start"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        pass
    return hw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("ner", "re"), required=True)
    ap.add_argument("--splits", required=True, help="directory with the task's train/valid/test jsonl + label maps")
    ap.add_argument("--out", required=True, help="NEW output directory (must not exist or be empty)")
    ap.add_argument("--model", default=DEFAULTS["model_name"], help="HF model id or local path")
    ap.add_argument("--tokenizer-dir", default=None, help="local tokenizer dir (offline / smoke runs)")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--max-length", type=int, default=DEFAULTS["max_length"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--max-rows", type=int, default=None, help="smoke only: cap rows per split")
    ap.add_argument("--tiny", action="store_true", help="smoke only: random miniature XLM-R (numbers are NOT results)")
    ap.add_argument("--split-version", default="v3", help="label recorded in the frozen config")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, DataCollatorWithPadding, Trainer, TrainingArguments)

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to write into non-empty {out}: retraining never overwrites existing evidence")
    out.mkdir(parents=True, exist_ok=True)
    sp = Path(a.splits)
    pre = a.task
    files = {k: sp / f"{pre}_{k}.jsonl" for k in ("train", "valid", "test")}
    maps = (sp / f"{pre}_label2id.json", sp / f"{pre}_id2label.json")
    for p in (*files.values(), *maps):
        if not p.exists():
            sys.exit(f"missing input {p}")

    cfg = {"task": a.task, "split_version": a.split_version, "model_name": a.model, "tiny_smoke": bool(a.tiny), "epochs": a.epochs, "batch_size": a.batch_size,
           "lr": a.lr, "max_length": a.max_length, "seed": a.seed, "fp16_if_cuda": True, "eval_strategy": "epoch", "save_strategy": "epoch",
           "load_best_model_at_end": True, "metric_for_best_model": "f1" if a.task == "ner" else "macro_f1", "selection_split": "valid", "test_evaluations_allowed": 1,
           "max_rows_smoke": a.max_rows, "inputs_sha256": {p.name: _sha(p) for p in (*files.values(), *maps)}, "original_hyperparameters_reference": DEFAULTS}
    cfg_text = json.dumps(cfg, indent=2, sort_keys=True)
    (out / "frozen_config.json").write_text(cfg_text + "\n")
    (out / "frozen_config.sha256").write_text(hashlib.sha256(cfg_text.encode()).hexdigest() + "\n")
    env = {"versions": _versions(), "hardware": _hardware(torch), "argv": sys.argv, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    label2id = json.load(open(maps[0]))
    id2label = {int(k): v for k, v in json.load(open(maps[1])).items()}
    ds = load_dataset("json", data_files={k: str(v) for k, v in files.items()})
    if a.max_rows:
        ds = {k: v.select(range(min(a.max_rows, len(v)))) for k, v in ds.items()}
        from datasets import DatasetDict
        ds = DatasetDict(ds)
    tok_src = a.tokenizer_dir or a.model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)

    if a.task == "ner":
        def tok_align(batch):
            enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=a.max_length)
            labs = []
            for i, tags in enumerate(batch["tags"]):
                prev, row = None, []
                for wid in enc.word_ids(batch_index=i):
                    row.append(-100 if wid is None or wid == prev else label2id[tags[wid]])
                    prev = wid
                labs.append(row)
            enc["labels"] = labs
            return enc
        tokenized = ds.map(tok_align, batched=True, remove_columns=ds["train"].column_names)
        collator = DataCollatorForTokenClassification(tokenizer)
        auto = AutoModelForTokenClassification
        from ml.training._span_metrics import classification_report, f1_score, precision_score, recall_score

        def to_tags(preds, labels):
            t, p = [], []
            for pr, lr in zip(preds, labels):
                tt, pp = [], []
                for pi, li in zip(pr, lr):
                    if li != -100:
                        tt.append(id2label[int(li)]); pp.append(id2label[int(pi)])
                t.append(tt); p.append(pp)
            return t, p

        def compute_metrics(ep):
            logits, labels = ep
            t, p = to_tags(np.argmax(logits, -1), labels)
            return {"precision": precision_score(t, p, zero_division=0), "recall": recall_score(t, p, zero_division=0), "f1": f1_score(t, p, zero_division=0)}
        best_metric = "f1"
    else:
        tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})

        def pre_re(batch):
            enc = tokenizer(batch["marked_text"], truncation=True, max_length=a.max_length)
            enc["labels"] = [label2id[r] for r in batch["relation"]]
            return enc
        tokenized = ds.map(pre_re, batched=True, remove_columns=ds["train"].column_names)
        collator = DataCollatorWithPadding(tokenizer)
        auto = AutoModelForSequenceClassification
        from sklearn.metrics import accuracy_score, f1_score

        def compute_metrics(ep):
            logits, labels = ep
            pr = np.argmax(logits, -1)
            return {"accuracy": accuracy_score(labels, pr), "macro_f1": f1_score(labels, pr, average="macro", zero_division=0)}
        best_metric = "macro_f1"

    if a.tiny:
        from transformers import XLMRobertaConfig
        c = XLMRobertaConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                             max_position_embeddings=a.max_length + 4, num_labels=len(label2id), id2label=id2label, label2id=label2id)
        model = auto.from_config(c)
    else:
        model = auto.from_pretrained(a.model, num_labels=len(label2id), id2label=id2label, label2id=label2id)
    if a.task == "re":
        model.resize_token_embeddings(len(tokenizer))

    targs = TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size,
                              per_device_eval_batch_size=a.batch_size * 2, learning_rate=a.lr, eval_strategy="epoch", save_strategy="epoch",
                              load_best_model_at_end=True, metric_for_best_model=best_metric, logging_steps=50, fp16=torch.cuda.is_available(),
                              report_to="none", seed=a.seed, save_total_limit=2)
    trainer = Trainer(model=model, args=targs, train_dataset=tokenized["train"], eval_dataset=tokenized["valid"], data_collator=collator, compute_metrics=compute_metrics)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    train_seconds = time.time() - t0
    val = trainer.evaluate()  # validation split only (best checkpoint already loaded)

    lock = out / "TEST_LOCK"
    if lock.exists():
        sys.exit("test split already evaluated for this run; refusing a second evaluation")
    lock.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    po = trainer.predict(tokenized["test"])  # the single locked test evaluation
    logits, labels = po.predictions, po.label_ids
    metrics = {"validation": {k: float(v) for k, v in val.items() if isinstance(v, (int, float))}}
    if a.task == "ner":
        t, p = to_tags(np.argmax(logits, -1), labels)
        rep = classification_report(t, p, zero_division=0, output_dict=True)
        metrics["test"] = {"overall_precision": float(precision_score(t, p, zero_division=0)), "overall_recall": float(recall_score(t, p, zero_division=0)),
                           "overall_f1": float(f1_score(t, p, zero_division=0)), "sentences": len(t),
                           "per_label": {k: {m: float(v[m]) for m in ("precision", "recall", "f1-score")} | {"support": int(v["support"])} for k, v in rep.items() if k not in ("micro avg", "macro avg", "weighted avg")}}
        with open(out / "test_predictions.jsonl", "w") as f:  # labels only, NO text
            for i, (tt, pp) in enumerate(zip(t, p)):
                f.write(json.dumps({"row": i, "gold": tt, "pred": pp}) + "\n")
    else:
        from sklearn.metrics import classification_report as skcr
        y_pred = np.argmax(logits, -1); present = sorted(set(labels) | set(y_pred))
        rep = skcr(labels, y_pred, labels=present, target_names=[id2label[i] for i in present], zero_division=0, output_dict=True)
        metrics["test"] = {"accuracy": float(accuracy_score(labels, y_pred)), "macro_f1_present_classes": float(f1_score(labels, y_pred, average="macro", zero_division=0)),
                           "classes_with_test_support": int(len(set(labels.tolist()))), "per_relation": {k: {m: float(v[m]) for m in ("precision", "recall", "f1-score")} | {"support": int(v["support"])} for k, v in rep.items() if k in {id2label[i] for i in present}}}
        with open(out / "test_predictions.jsonl", "w") as f:
            for i, (g, pr) in enumerate(zip(labels.tolist(), y_pred.tolist())):
                f.write(json.dumps({"row": i, "gold": id2label[g], "pred": id2label[pr]}) + "\n")
    env["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env["train_wall_seconds"] = round(train_seconds, 1)
    env["train_runtime_trainer"] = next((h.get("train_runtime") for h in trainer.state.log_history if "train_runtime" in h), None)
    if torch.cuda.is_available():
        env["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    try:
        import resource
        env["host_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        pass
    env["best_checkpoint"] = trainer.state.best_model_checkpoint
    env["best_validation_metric"] = trainer.state.best_metric
    env["epochs_completed"] = float(trainer.state.epoch or 0)
    env["tiny_smoke"] = bool(a.tiny)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "run_environment.json").write_text(json.dumps(env, indent=2) + "\n")
    (out / "training_log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2) + "\n")
    trainer.save_model(str(out / "model")); tokenizer.save_pretrained(str(out / "model"))
    (out / "model" / "label2id.json").write_text(json.dumps(label2id, indent=2)); (out / "model" / "id2label.json").write_text(json.dumps({str(k): v for k, v in id2label.items()}, indent=2))
    print(json.dumps({"out": str(out), "epochs_completed": env["epochs_completed"], "best_checkpoint": env["best_checkpoint"], "test": {k: v for k, v in metrics["test"].items() if not isinstance(v, dict)}, "tiny_smoke": bool(a.tiny)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
