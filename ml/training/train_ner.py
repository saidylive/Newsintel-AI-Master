# %% [markdown]
# # 03 — Train Generic Multilingual NER Model
#
# **Purpose:** fine-tune a small multilingual token-classification model on the
# unified BIO dataset from notebook 02, evaluate with seqeval (overall +
# per-label F1), export a `predict_entities(text)` helper, and optionally
# export ONNX + INT8 for CPU deployment.
#
# Colab-friendly defaults: 2 epochs, batch 16. Bump `CFG` for a real run.

# %%
import json, os
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")
if REPO_DIR.startswith("/content/drive") and not Path(DRIVE_ROOT).exists():
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"Drive mount unavailable ({exc}); set NEWSINTEL_ROOT to a local path")

ROOT = Path(REPO_DIR)
# Make the repo importable so `ml.common` resolves in Colab as well as locally.
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "generic" / "processed"
MODEL_DIR = ROOT / "models" / "generic" / "ner" / "xlmr_generic_ner"
REPORTS = ROOT / "reports" / "generic"
REPORTS.mkdir(parents=True, exist_ok=True)

CFG = {
    "model_name": "xlm-roberta-base",     # alt: "distilbert-base-multilingual-cased"
    "epochs": 2,                          # ↑ to 5–8 for a full run
    "batch_size": 16,
    "lr": 2e-5,
    "max_length": 256,
    "export_onnx": True,                  # optional CPU deployment export
}

# Reproducible configuration: ml/configs/named_entity_recognition.yaml and NEWSINTEL_NAMED_ENTITY_RECOGNITION_*
# env vars override the defaults above. No-ops if neither is present, so this
# notebook still runs standalone in a fresh Colab runtime.
try:
    from ml.common.config import apply_overrides
    CFG = apply_overrides("named_entity_recognition", CFG)
except Exception as exc:  # pragma: no cover - Colab without a checkout
    print(f"config, using in-file defaults ({exc})")
print(CFG)

# %% [markdown]
# ## Load processed dataset + label maps

# %%
from datasets import load_dataset

label2id = json.load(open(PROCESSED / "ner_label2id.json"))
id2label = {int(k): v for k, v in json.load(open(PROCESSED / "ner_id2label.json")).items()}

ds = load_dataset("json", data_files={
    "train": str(PROCESSED / "ner_train.jsonl"),
    "valid": str(PROCESSED / "ner_valid.jsonl"),
    "test": str(PROCESSED / "ner_test.jsonl"),
})
print(ds)

# %% [markdown]
# ## Tokenize with word–subword alignment
#
# Standard HF alignment: first subword of a word gets the word's label,
# continuation subwords get `-100` (ignored by the loss).

# %%
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])

def tokenize_and_align(batch):
    enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True,
                    max_length=CFG["max_length"])
    all_labels = []
    for i, tags in enumerate(batch["tags"]):
        word_ids, prev, labels = enc.word_ids(batch_index=i), None, []
        for wid in word_ids:
            if wid is None:
                labels.append(-100)
            elif wid != prev:
                labels.append(label2id[tags[wid]])
            else:
                labels.append(-100)
            prev = wid
        all_labels.append(labels)
    enc["labels"] = all_labels
    return enc

tokenized = ds.map(tokenize_and_align, batched=True,
                   remove_columns=ds["train"].column_names)

# %% [markdown]
# ## Train

# %%
import numpy as np
import evaluate
from transformers import (AutoModelForTokenClassification, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)

seqeval = evaluate.load("seqeval")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    true_tags, pred_tags = [], []
    for p_row, l_row in zip(preds, labels):
        t, p = [], []
        for p_i, l_i in zip(p_row, l_row):
            if l_i != -100:
                t.append(id2label[int(l_i)])
                p.append(id2label[int(p_i)])
        true_tags.append(t)
        pred_tags.append(p)
    res = seqeval.compute(predictions=pred_tags, references=true_tags, zero_division=0)
    return {"precision": res["overall_precision"], "recall": res["overall_recall"],
            "f1": res["overall_f1"], "accuracy": res["overall_accuracy"]}

model = AutoModelForTokenClassification.from_pretrained(
    CFG["model_name"], num_labels=len(label2id), id2label=id2label, label2id=label2id)

args = TrainingArguments(
    output_dir=str(MODEL_DIR / "checkpoints"),
    num_train_epochs=CFG["epochs"],
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"] * 2,
    learning_rate=CFG["lr"],
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=50,
    fp16=__import__("torch").cuda.is_available(),
    report_to="none",
    seed=13,
)
trainer = Trainer(model=model, args=args,
                  train_dataset=tokenized["train"], eval_dataset=tokenized["valid"],
                  data_collator=DataCollatorForTokenClassification(tokenizer),
                  compute_metrics=compute_metrics)
from ml.common.runlog import Run, backup_files, guard_model_dir, language_of

guard_model_dir(MODEL_DIR)
backup_files(REPORTS, ("ner_*",))
run = Run("ner", ROOT, CFG)
run.train(trainer)

# %% [markdown]
# ## Evaluate — overall + per-label F1

# %%
preds_out = trainer.predict(tokenized["test"])
preds = np.argmax(preds_out.predictions, axis=-1)
true_tags, pred_tags = [], []
for p_row, l_row in zip(preds, preds_out.label_ids):
    t, p = [], []
    for p_i, l_i in zip(p_row, l_row):
        if l_i != -100:
            t.append(id2label[int(l_i)])
            p.append(id2label[int(p_i)])
    true_tags.append(t)
    pred_tags.append(p)

full = seqeval.compute(predictions=pred_tags, references=true_tags, zero_division=0)
overall = {k: v for k, v in full.items() if k.startswith("overall")}
per_label = {k: v for k, v in full.items() if not k.startswith("overall")}
print("overall:", {k: round(v, 4) for k, v in overall.items()})

import pandas as pd
per_df = pd.DataFrame(per_label).T[["precision", "recall", "f1", "number"]].sort_values("f1", ascending=False)
per_df.to_csv(REPORTS / "ner_per_label_metrics.csv")
json.dump({**overall, "config": CFG}, open(REPORTS / "ner_test_metrics.json", "w"), indent=2, default=float)
per_df

# %% [markdown]
# ## Save model

# %%
MODEL_DIR.mkdir(parents=True, exist_ok=True)
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
run.saved_model(MODEL_DIR)
print("saved model →", MODEL_DIR)

# %% [markdown]
# ## Inference helper — `predict_entities(text)`

# %%
from transformers import pipeline

ner_pipe = pipeline("token-classification", model=str(MODEL_DIR),
                    tokenizer=str(MODEL_DIR), aggregation_strategy="simple",
                    device=0 if __import__("torch").cuda.is_available() else -1)

def predict_entities(text):
    """→ [{'text','type','start','end','score'}] for a raw article string."""
    return [{"text": e["word"].strip(), "type": e["entity_group"],
             "start": int(e["start"]), "end": int(e["end"]),
             "score": round(float(e["score"]), 4)}
            for e in ner_pipe(text)]

for demo in ["সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত হয়েছেন।",
             "A cyclone hit Chattogram on Sunday, damaging rice fields."]:
    print(demo, "→", predict_entities(demo))

# %% [markdown]
# ## Export test-set predictions and per-language / per-source scores

# %%
rows = []
for tokens_true, tokens_pred, ex in zip(true_tags, pred_tags, ds["test"]):
    rows.append({"record_id": ex["record_id"], "article_id": ex["article_id"],
                 "tokens": ex["tokens"][:len(tokens_true)], "gold": tokens_true,
                 "pred": tokens_pred, "lang": ex["lang"], "source": ex["source"]})
with open(REPORTS / "ner_test_predictions.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows):,} prediction rows → {REPORTS/'ner_test_predictions.jsonl'}")
run.predictions(rows)

def scores(subset):
    res = seqeval.compute(predictions=[r["pred"] for r in subset],
                          references=[r["gold"] for r in subset], zero_division=0)
    return {"sentences": len(subset), **{k: float(v) for k, v in res.items() if k.startswith("overall")},
            "per_label": {k: {m: float(x) for m, x in v.items()}
                          for k, v in res.items() if not k.startswith("overall")}}

for field in ("lang", "source"):
    run.metrics("per_language_metrics.json" if field == "lang" else "per_source_metrics.json",
                {value: scores([r for r in rows if r[field] == value])
                 for value in sorted({r[field] for r in rows})})
