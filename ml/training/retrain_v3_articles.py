#!/usr/bin/env python
"""Retrain the three ARTICLE-level models (relevance / event_type / evidence) on a leakage-controlled split.

Why a new script: ``train_event_detector.py`` / ``train_event_classifier.py`` / ``train_evidence_selector.py`` are
Colab notebooks that build their OWN random split from parquet files and write into ``models/generic``. Retraining on the
corrected JOINT article split must read the materialised split files and must never overwrite existing checkpoints.
This script re-implements the original recipes (loss, sampler, threshold rules, metrics) and adds the v0.3 protocol of
``ml.training.retrain_v3``:

* configuration FROZEN (``frozen_config.json`` + sha256, input files hashed) before any training;
* output directory must be new/empty;
* best checkpoint chosen on the VALIDATION split only; thresholds are chosen on VALIDATION only;
* the TEST split is evaluated exactly once (``TEST_LOCK``, created atomically before the test forward pass);
* predictions are saved as row index + gold label + probability only (NO text);
* hardware / runtime / versions recorded in ``run_environment.json``; ``model_manifest.json`` lets a model card be regenerated.

    python -m ml.training.retrain_v3_articles --task relevance  --splits <dir with train/valid/test.jsonl> --out <NEW dir>
    python -m ml.training.retrain_v3_articles --task event_type --splits <dir> --out <NEW dir>
    python -m ml.training.retrain_v3_articles --task evidence   --splits <dir> --out <NEW dir>

Input row schemas (jsonl, one split file per line-set):
  relevance / event_type: {article_id, text, relevant, has_accident, has_disaster, has_crime, has_crop_report, combo, language, source}
  evidence: {document_id, target_type, target, target_description, event_type, sentence, sentence_index, label, language, source}

``--tiny`` builds a randomly initialised miniature XLM-R (SMOKE_ONLY: proves the code path; its numbers are NOT results).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ml.training.retrain_v3 import _hardware, _sha, _versions

EVENT_LABELS = ["accident", "disaster", "crime"]          # train_event_classifier.py:112 / :135
EVENT_FLAGS = ["has_accident", "has_disaster", "has_crime"]  # train_event_classifier.py:135

# Published configurations (research_reports/preprint_v0.3/05_RETRAINING_CONFIGS.json, "hyperparameters_published").
# NOTE: the in-file CFG / ml/configs/*.yaml of the relevance and event-type scripts say 5 epochs, batch 64, lr 3e-5,
# bf16 + warmup 0.06. The published models were trained with 3 / 16 / 2e-5 / fp16 / no warmup; we follow the PUBLISHED
# values (override with flags). The divergence is recorded in frozen_config.json -> "recipe_notes".
RECIPES = {
    "relevance": {"epochs": 3, "batch_size": 16, "lr": 2e-5, "max_length": 256, "warmup_ratio": 0.0, "precision": "fp16_if_cuda",
                  "recall_floor": 0.97, "metric_for_best_model": "f1", "early_stopping_patience": None, "balance_sources": False},
    "event_type": {"epochs": 3, "batch_size": 16, "lr": 2e-5, "max_length": 256, "warmup_ratio": 0.0, "precision": "fp16_if_cuda",
                   "pos_weight_cap": 10.0, "metric_for_best_model": "macro_f1", "early_stopping_patience": None, "balance_sources": False},
    "evidence": {"epochs": 5, "batch_size": 256, "lr": 5e-5, "max_length": 192, "warmup_ratio": 0.06, "precision": "bf16_else_fp16_if_cuda",
                 "metric_for_best_model": "f1", "early_stopping_patience": 2, "balance_sources": True},
}
SEED = 13
THRESHOLD_GRID = (0.1, 0.9, 33)  # np.linspace(0.1, 0.9, 33), train_event_classifier.py:300


# ───────────────────────── pure helpers (numpy / sklearn only; unit-tested) ─────────────────────────
def select_recall_floor_threshold(y, p, recall_floor: float = 0.97) -> dict:
    """Highest probability threshold whose VALIDATION recall >= floor (train_event_detector.py:265-275, same arrays/indices).

    ``precision_recall_curve`` returns thresholds ascending and recall descending, so the admissible indices form a
    prefix and ``ok[-1]`` is the highest admissible threshold. Falls back to 0.5 when the floor is unreachable.
    """
    import numpy as np
    from sklearn.metrics import precision_recall_curve
    y, p = np.asarray(y), np.asarray(p)
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= recall_floor)[0]
    if len(ok):
        return {"threshold": float(thr[ok[-1]]), "floor_reachable": True, "validation_precision_at_threshold": float(prec[ok[-1]]),
                "validation_recall_at_threshold": float(rec[ok[-1]])}
    return {"threshold": 0.5, "floor_reachable": False, "validation_precision_at_threshold": None, "validation_recall_at_threshold": None}


def select_label_thresholds(y_mat, prob, labels=EVENT_LABELS, grid=THRESHOLD_GRID) -> dict:
    """Per-label threshold maximising VALIDATION F1 over linspace(0.1, 0.9, 33); first best wins, rounded to 3 dp
    (train_event_classifier.py:297-305)."""
    import numpy as np
    from sklearn.metrics import f1_score
    y_mat, prob = np.asarray(y_mat), np.asarray(prob)
    out, val_f1 = {}, {}
    for i, lab in enumerate(labels):
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(*grid):
            f1 = f1_score(y_mat[:, i], (prob[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
        out[lab] = round(best_t, 3)
        val_f1[lab] = float(best_f1)
    return {"thresholds": out, "validation_f1_at_threshold": val_f1}


def class_weights(labels):
    """n / (2 * bincount): inverse-frequency class weights (train_event_detector.py:200, train_evidence_selector.py:185)."""
    import numpy as np
    labels = np.asarray(labels)
    return len(labels) / (2 * np.bincount(labels, minlength=2))


def pos_weights(y_mat, cap: float = 10.0):
    """BCE pos_weight = min(neg / max(pos, 1), cap) per label (train_event_classifier.py:219-222)."""
    import numpy as np
    y_mat = np.asarray(y_mat)
    pos = y_mat.sum(0)
    neg = len(y_mat) - pos
    return np.minimum(neg / np.maximum(pos, 1), cap)


def source_sample_weights(sources):
    """Inverse source frequency per row (train_evidence_selector.py:193-196). Drawn with replacement, num_samples = n:
    every source receives equal expected mass, i.e. minority sources are oversampled."""
    cnt = Counter(sources)
    return [1.0 / cnt[s] for s in sources]


def build_condition(ex: dict) -> str:
    """Condition segment of the (condition, sentence) pair (train_evidence_selector.py:136-137)."""
    return (f"type: {ex['target_type']} | target: {ex['target']} | need: {ex['target_description']} | event: {ex.get('event_type', '')}")


def ranking_by_unit(keys, probs, labels) -> dict:
    """Per (document, target) unit ranking metrics, original definition (train_evidence_selector.py:319-339).

    Only 'valid' units (>= 1 gold positive and >= 2 candidate sentences) are scored. recall@k = positives in top-k /
    min(n_pos, k). Ties broken by row order (stable sort), as in the original. Returns {key: {recall@1,3,5, mrr, ndcg@5}}.
    """
    import numpy as np
    probs = np.asarray(probs, dtype=float)
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)

    def dcg(rels):
        return sum(r / np.log2(j + 2) for j, r in enumerate(rels))

    out = {}
    for k, idx in groups.items():
        lab = [int(labels[i]) for i in sorted(idx, key=lambda i: -probs[i])]
        n_pos = sum(lab)
        if n_pos == 0 or len(lab) < 2:
            continue
        r = {f"recall@{m}": sum(lab[:m]) / min(n_pos, m) for m in (1, 3, 5)}
        first = next((j for j, l in enumerate(lab) if l), None)
        r["mrr"] = 1.0 / (first + 1) if first is not None else 0.0
        ideal = dcg(sorted(lab, reverse=True)[:5])
        r["ndcg@5"] = dcg(lab[:5]) / ideal if ideal else 0.0
        out[k] = r
    return out


RANK_KEYS = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"]


def mean_ranking(per_unit: dict, keys=None):
    import numpy as np
    keys = list(per_unit) if keys is None else [k for k in keys if k in per_unit]
    if not keys:
        return None
    return {"n_units": len(keys), **{m: round(float(np.mean([per_unit[k][m] for k in keys])), 4) for m in RANK_KEYS}}


def acquire_test_lock(out: Path) -> None:
    """Create TEST_LOCK atomically; a second test evaluation of the same run directory refuses to run."""
    lock = Path(out) / "TEST_LOCK"
    try:
        with open(lock, "x") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    except FileExistsError:
        sys.exit("test split already evaluated for this run; refusing a second evaluation")


def _read_jsonl(path: Path, max_rows=None) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if max_rows and len(rows) >= max_rows:
                    break
    return rows


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


REQUIRED = {
    "relevance": ["article_id", "text", "relevant", "language", "source"],
    "event_type": ["article_id", "text", "relevant", *EVENT_FLAGS, "language", "source"],
    "evidence": ["document_id", "target_type", "target", "target_description", "sentence", "label", "language", "source"],
}


def prepare_rows(task: str, rows: list) -> tuple:
    """-> (kept_rows, src_row_index list, dropped_count). Event-type drops 'crop-only' rows exactly like the original
    (train_event_classifier.py:136-138 keeps no_event rows + rows with a target type). ``src_row`` keeps the position in the
    split file so that predictions stay joinable to it."""
    for r in rows[:1]:
        miss = [k for k in REQUIRED[task] if k not in r]
        if miss:
            sys.exit(f"{task}: input rows lack fields {miss} (expected schema {REQUIRED[task]})")
    keep, src, dropped = [], [], 0
    for i, r in enumerate(rows):
        if task == "event_type" and int(r["relevant"]) == 1 and sum(int(r[f]) for f in EVENT_FLAGS) == 0:
            dropped += 1
            continue
        keep.append(r)
        src.append(i)
    return keep, src, dropped


# ───────────────────────── main ─────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=tuple(RECIPES), required=True)
    ap.add_argument("--splits", required=True, help="directory holding train.jsonl / valid.jsonl / test.jsonl for this task")
    ap.add_argument("--out", required=True, help="NEW output directory (must not exist or be empty)")
    ap.add_argument("--model", default="xlm-roberta-base", help="HF model id or local path")
    ap.add_argument("--tokenizer-dir", default=None, help="local tokenizer dir (offline / smoke runs)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--num-workers", type=int, default=None, help="dataloader workers (evidence default min(8, cpus); else 0)")
    ap.add_argument("--max-rows", type=int, default=None, help="smoke only: cap rows per split")
    ap.add_argument("--tiny", action="store_true", help="SMOKE_ONLY: random miniature XLM-R (numbers are NOT results)")
    ap.add_argument("--split-version", default="joint_v4", help="label recorded in the frozen config")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to write into non-empty {out}: retraining never overwrites existing evidence")
    sp = Path(a.splits)
    files = {k: sp / f"{k}.jsonl" for k in ("train", "valid", "test")}
    for p in files.values():
        if not p.exists():
            sys.exit(f"missing input {p}")
    out.mkdir(parents=True, exist_ok=True)

    import os
    import numpy as np
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainingArguments, XLMRobertaConfig)
    from sklearn.metrics import (average_precision_score, f1_score, precision_recall_fscore_support, precision_score, recall_score,
                                 roc_auc_score)

    rc = dict(RECIPES[a.task])
    for k_cli, k in (("epochs", "epochs"), ("batch_size", "batch_size"), ("lr", "lr"), ("max_length", "max_length")):
        if getattr(a, k_cli) is not None:
            rc[k] = getattr(a, k_cli)
    num_workers = a.num_workers if a.num_workers is not None else (min(8, os.cpu_count() or 1) if a.task == "evidence" else 0)
    cuda = torch.cuda.is_available()
    if a.task == "evidence":
        bf16 = bool(cuda and torch.cuda.is_bf16_supported()); fp16 = bool(cuda and not bf16)
    else:
        bf16, fp16 = False, bool(cuda)
    precision = "bf16" if bf16 else "fp16" if fp16 else "fp32"

    raw = {k: _read_jsonl(p, a.max_rows) for k, p in files.items()}
    data, src_rows, dropped = {}, {}, {}
    for k in raw:
        data[k], src_rows[k], dropped[k] = prepare_rows(a.task, raw[k])
    if a.task == "evidence":
        y = {k: np.array([int(r["label"]) for r in data[k]]) for k in data}
    elif a.task == "relevance":
        y = {k: np.array([int(r["relevant"]) for r in data[k]]) for k in data}
    else:
        y = {k: np.array([[int(r[f]) for f in EVENT_FLAGS] for r in data[k]]) for k in data}

    cfg = {"task": a.task, "split_version": a.split_version, "model_name": a.model, "tiny_smoke": bool(a.tiny), **rc, "seed": a.seed,
           "precision_resolved": precision, "dataloader_workers": num_workers, "eval_strategy": "epoch", "save_strategy": "epoch",
           "load_best_model_at_end": True, "selection_split": "valid", "threshold_selection_split": "valid", "test_evaluations_allowed": 1,
           "labels": EVENT_LABELS if a.task == "event_type" else (["not_evidence", "evidence"] if a.task == "evidence" else ["not_relevant", "relevant"]),
           "rows": {k: len(data[k]) for k in data}, "rows_dropped_crop_only": dropped, "max_rows_smoke": a.max_rows,
           "git_commit": _git_commit(), "inputs_sha256": {p.name: _sha(p) for p in files.values()},
           "recipe_reference": {"relevance": "ml/training/train_event_detector.py", "event_type": "ml/training/train_event_classifier.py",
                                "evidence": "ml/training/train_evidence_selector.py"}[a.task],
           "recipe_notes": ("epochs/batch/lr follow the PUBLISHED values (05_RETRAINING_CONFIGS.json), not the in-file CFG/yaml defaults "
                            "(5 / 64 / 3e-5, bf16, warmup 0.06) of the notebook sources; override with flags")
           if a.task != "evidence" else "identical to ml/configs/evidence_selection.yaml"}
    cfg_text = json.dumps(cfg, indent=2, sort_keys=True)
    (out / "frozen_config.json").write_text(cfg_text + "\n")
    cfg_sha = hashlib.sha256(cfg_text.encode()).hexdigest()
    (out / "frozen_config.sha256").write_text(cfg_sha + "\n")
    env = {"versions": _versions(), "hardware": _hardware(torch), "argv": sys.argv, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "precision": precision, "tiny_smoke": bool(a.tiny), "status": "SMOKE_ONLY" if a.tiny else "RUN"}

    # ── tokenise ──
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer_dir or a.model)

    def encode(rows):
        ids, att = [], []
        for s in range(0, len(rows), 2000):
            chunk = rows[s:s + 2000]
            if a.task == "evidence":
                enc = tokenizer([build_condition(r) for r in chunk], [r["sentence"] for r in chunk], truncation=True, max_length=rc["max_length"],
                                return_token_type_ids=False)
            else:
                enc = tokenizer([r["text"] for r in chunk], truncation=True, max_length=rc["max_length"], return_token_type_ids=False)
            ids += enc["input_ids"]; att += enc["attention_mask"]
        return ids, att

    class Enc(torch.utils.data.Dataset):
        def __init__(self, rows, labels):
            self.ids, self.att = encode(rows)
            self.labels = labels.astype("float32") if a.task == "event_type" else labels

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            lab = self.labels[i]
            return {"input_ids": self.ids[i], "attention_mask": self.att[i], "labels": lab.tolist() if a.task == "event_type" else int(lab)}

    ds = {k: Enc(data[k], y[k]) for k in data}

    # ── model ──
    n_labels = 3 if a.task == "event_type" else 2
    id2label = {i: l for i, l in enumerate(cfg["labels"])}
    kw = dict(num_labels=n_labels, id2label=id2label, label2id={l: i for i, l in id2label.items()})
    if a.task == "event_type":
        kw["problem_type"] = "multi_label_classification"
    if a.tiny:
        c = XLMRobertaConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                             max_position_embeddings=rc["max_length"] + 4, pad_token_id=tokenizer.pad_token_id or 1, **kw)
        model = AutoModelForSequenceClassification.from_config(c)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(a.model, **kw)

    import torch.nn.functional as F
    loss_weight = None
    if a.task in ("relevance", "evidence"):
        loss_weight = torch.tensor(class_weights(y["train"]), dtype=torch.float32)
    else:
        loss_weight = torch.tensor(pos_weights(y["train"], rc["pos_weight_cap"]), dtype=torch.float32)
    sample_weights = source_sample_weights([r["source"] for r in data["train"]]) if rc["balance_sources"] else None
    cfg_runtime = {"class_or_pos_weight": [round(float(x), 4) for x in loss_weight], "source_counts": dict(Counter(r["source"] for r in data["train"]))
                   if sample_weights else None}

    class ArticleTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            out_ = model(**inputs)
            w = loss_weight.to(out_.logits.device)
            if a.task == "event_type":
                loss = F.binary_cross_entropy_with_logits(out_.logits, labels.float(), pos_weight=w)
            else:
                loss = F.cross_entropy(out_.logits, labels, weight=w)
            return (loss, out_) if return_outputs else loss

        def get_train_dataloader(self):
            if not sample_weights:
                return super().get_train_dataloader()
            g = torch.Generator().manual_seed(a.seed)
            sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True, generator=g)
            return torch.utils.data.DataLoader(self.train_dataset, batch_size=self.args.train_batch_size, sampler=sampler, collate_fn=self.data_collator,
                                               num_workers=self.args.dataloader_num_workers, pin_memory=self.args.dataloader_pin_memory)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def compute_metrics(ep):
        logits, labels = ep
        if a.task == "event_type":  # fixed 0.5 during training-time selection (train_event_classifier.py:241-245)
            pr = (sigmoid(logits) >= 0.5).astype(int)
            return {"micro_f1": f1_score(labels, pr, average="micro", zero_division=0), "macro_f1": f1_score(labels, pr, average="macro", zero_division=0)}
        pr = logits.argmax(-1)
        if a.task == "relevance":
            return {"f1": f1_score(labels, pr, zero_division=0)}
        return {"f1": f1_score(labels, pr, zero_division=0), "precision": precision_score(labels, pr, zero_division=0), "recall": recall_score(labels, pr, zero_division=0)}

    warm = rc["warmup_ratio"]
    warm_kw = {"warmup_ratio": warm} if "warmup_ratio" in TrainingArguments.__dataclass_fields__ else {"warmup_steps": warm}
    targs = TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=rc["epochs"], per_device_train_batch_size=rc["batch_size"],
                              per_device_eval_batch_size=rc["batch_size"] * 2, learning_rate=rc["lr"], bf16=bf16, fp16=fp16,
                              dataloader_num_workers=num_workers, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                              metric_for_best_model=rc["metric_for_best_model"], logging_steps=50, report_to="none", seed=a.seed, save_total_limit=2,
                              use_cpu=not cuda, **warm_kw)
    if cuda and a.task == "evidence":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    cbs = [EarlyStoppingCallback(early_stopping_patience=rc["early_stopping_patience"])] if rc["early_stopping_patience"] else []
    trainer = ArticleTrainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["valid"], data_collator=DataCollatorWithPadding(tokenizer),
                             compute_metrics=compute_metrics, callbacks=cbs)
    t0 = time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    train_seconds = time.time() - t0
    val_metrics = trainer.evaluate()  # validation only (best checkpoint already loaded)

    def scores(split):
        logits = trainer.predict(ds[split]).predictions
        if a.task == "event_type":
            return sigmoid(logits.astype("float64"))
        e = np.exp(logits.astype("float64") - logits.max(-1, keepdims=True))
        return (e / e.sum(-1, keepdims=True))[:, 1]

    # ── thresholds: VALIDATION only; written before the test split is touched ──
    val_prob = scores("valid")
    if a.task == "relevance":
        th = select_recall_floor_threshold(y["valid"], val_prob, rc["recall_floor"])
        th.update({"recall_floor": rc["recall_floor"], "rule": "highest validation threshold with validation recall >= floor; else 0.5", "apply": "p_relevant >= threshold"})
        thr_file = {"relevance": th}
        decision = lambda p: (p >= th["threshold"]).astype(int)  # noqa: E731
    elif a.task == "event_type":
        sel = select_label_thresholds(y["valid"], val_prob)
        thr_file = {"thresholds": sel["thresholds"], "validation_f1_at_threshold": sel["validation_f1_at_threshold"],
                    "rule": "per label: argmax validation F1 over linspace(0.1, 0.9, 33), first best, 3 dp", "apply": "fired[i] = sigmoid(logit_i) >= thresholds[label_i]"}
        tvec = np.array([sel["thresholds"][l] for l in EVENT_LABELS])
        decision = lambda p: (p >= tvec).astype(int)  # noqa: E731
    else:
        thr_file = {"threshold": 0.5, "rule": "fixed 0.5 as in train_evidence_selector.py:287 (not tuned)", "apply": "p_evidence >= threshold"}
        decision = lambda p: (p >= 0.5).astype(int)  # noqa: E731
    thr_file.update({"selected_on": "valid", "validation_rows": len(y["valid"]), "test_used": False})
    (out / "thresholds.json").write_text(json.dumps(thr_file, indent=2) + "\n")

    def dump_preds(path, split, prob, pred):
        with open(path, "w") as f:  # row index + gold + probability only: NO text
            for j, (row, g, pr_, pd_) in enumerate(zip(src_rows[split], y[split].tolist(), prob.tolist(), pred.tolist())):
                f.write(json.dumps({"row": row, "gold": g, "prob": [round(v, 6) for v in pr_] if a.task == "event_type" else round(pr_, 6), "pred": pd_}) + "\n")

    dump_preds(out / "validation_predictions.jsonl", "valid", val_prob, decision(val_prob))

    # ── the single locked test evaluation ──
    acquire_test_lock(out)
    test_prob = scores("test")
    test_pred = decision(test_prob)
    dump_preds(out / "test_predictions.jsonl", "test", test_prob, test_pred)
    yt = y["test"]

    def prf(g, p):
        pr_, rc_, f_, _ = precision_recall_fscore_support(g, p, average="binary", zero_division=0)
        return float(pr_), float(rc_), float(f_)

    def auc(g, s):
        return float(roc_auc_score(g, s)) if len(set(np.asarray(g).tolist())) > 1 else None

    metrics = {"status": "SMOKE_ONLY" if a.tiny else "RETRAINED_UNREVIEWED", "validation": {k: float(v) for k, v in val_metrics.items() if isinstance(v, (int, float))}}
    if a.task == "relevance":
        p_, r_, f_ = prf(yt, test_pred)
        metrics["test"] = {"threshold": thr_file["relevance"]["threshold"], "precision": p_, "recall": r_, "f1": f_, "roc_auc": auc(yt, test_prob),
                           "pr_auc": float(average_precision_score(yt, test_prob)) if yt.sum() else None, "n": int(len(yt)), "positives": int(yt.sum()),
                           "confusion": {"tn": int(((yt == 0) & (test_pred == 0)).sum()), "fp": int(((yt == 0) & (test_pred == 1)).sum()),
                                         "fn": int(((yt == 1) & (test_pred == 0)).sum()), "tp": int(((yt == 1) & (test_pred == 1)).sum())}}
    elif a.task == "event_type":
        per = {}
        for i, l in enumerate(EVENT_LABELS):
            p_, r_, f_ = prf(yt[:, i], test_pred[:, i])
            per[l] = {"threshold": thr_file["thresholds"][l], "precision": p_, "recall": r_, "f1": f_, "support": int(yt[:, i].sum()), "roc_auc": auc(yt[:, i], test_prob[:, i])}
        pred05 = (test_prob >= 0.5).astype(int)
        gold_evt, pred_evt = (yt.sum(1) > 0).astype(int), (test_pred.sum(1) > 0).astype(int)
        pe, re_, fe = prf(gold_evt, pred_evt)
        metrics["test"] = {"n": int(len(yt)), "per_label": per, "macro_f1": float(f1_score(yt, test_pred, average="macro", zero_division=0)),
                           "micro_precision": float(precision_score(yt, test_pred, average="micro", zero_division=0)),
                           "micro_recall": float(recall_score(yt, test_pred, average="micro", zero_division=0)),
                           "micro_f1": float(f1_score(yt, test_pred, average="micro", zero_division=0)),
                           "macro_f1_at_0.5": float(f1_score(yt, pred05, average="macro", zero_division=0)),
                           "micro_f1_at_0.5": float(f1_score(yt, pred05, average="micro", zero_division=0)),
                           "is_event_any_head": {"precision": pe, "recall": re_, "f1": fe}}
    else:
        p_, r_, f_ = prf(yt, test_pred)
        srcs = np.array([r["source"] for r in data["test"]])
        per_src = {}
        for s in sorted(set(srcs.tolist())):
            m = srcs == s
            ps, rs, fs = prf(yt[m], test_pred[m])
            per_src[s] = {"n": int(m.sum()), "positives": int(yt[m].sum()), "precision": ps, "recall": rs, "f1": fs, "roc_auc": auc(yt[m], test_prob[m])}
        keys = [(r["document_id"], r["target_type"], r["target"]) for r in data["test"]]  # original unit key (train_evidence_selector.py:316)
        per_unit = ranking_by_unit(keys, test_prob, yt)
        unit_src = {}
        for k, r in zip(keys, data["test"]):
            unit_src[k] = r["source"]
        rank_src = {s: mean_ranking(per_unit, [k for k in per_unit if unit_src[k] == s]) for s in sorted(set(unit_src.values()))}
        metrics["test"] = {"n": int(len(yt)), "positives": int(yt.sum()), "precision": p_, "recall": r_, "f1": f_, "roc_auc": auc(yt, test_prob),
                           "pr_auc": float(average_precision_score(yt, test_prob)) if yt.sum() else None, "per_source": per_src,
                           "ranking": mean_ranking(per_unit), "ranking_by_source": rank_src, "ranking_unit": "(document_id, target_type, target); valid = >=1 positive and >=2 sentences"}
    metrics["runtime_weights"] = cfg_runtime

    env["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env["train_wall_seconds"] = round(train_seconds, 1)
    env["train_runtime_trainer"] = next((h.get("train_runtime") for h in trainer.state.log_history if "train_runtime" in h), None)
    if cuda:
        env["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    try:
        import resource
        env["host_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        pass
    env["best_checkpoint"] = trainer.state.best_model_checkpoint
    env["best_validation_metric"] = trainer.state.best_metric
    env["epochs_completed"] = float(trainer.state.epoch or 0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "training_log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2) + "\n")
    trainer.save_model(str(out / "model")); tokenizer.save_pretrained(str(out / "model"))
    weights = next((p for n in ("model.safetensors", "pytorch_model.bin") for p in [out / "model" / n] if p.exists()), None)
    env["checkpoint_sha256"] = _sha(weights) if weights else None
    (out / "run_environment.json").write_text(json.dumps(env, indent=2) + "\n")
    manifest = {"status": metrics["status"], "task": a.task, "base_model": a.model, "labels": cfg["labels"], "max_length": rc["max_length"],
                "input_kind": {"relevance": "text", "event_type": "text (multi-label, sigmoid)", "evidence": "text_pair (condition, sentence)"}[a.task],
                "input_template": "type: {target_type} | target: {target} | need: {target_description} | event: {event_type}" if a.task == "evidence" else "title\\nbody (the `text` field)",
                "thresholds": thr_file, "precision": precision, "split_version": a.split_version, "frozen_config_sha256": cfg_sha,
                "checkpoint_sha256": env["checkpoint_sha256"], "inputs_sha256": cfg["inputs_sha256"], "seed": a.seed, "epochs_completed": env["epochs_completed"],
                "test_metrics_file": "metrics.json", "train_rows": len(data["train"]), "model_dir": "model"}
    (out / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(out), "status": metrics["status"], "epochs_completed": env["epochs_completed"],
                      "test": {k: v for k, v in metrics["test"].items() if not isinstance(v, (dict, list))}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
