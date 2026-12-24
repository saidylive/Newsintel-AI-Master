# %% [markdown]
# # 05 — Train Generic Relation Extraction Model
#
# **Purpose:** sentence-level pair classification. Input is `marked_text`
# (with `[E1]…[/E1]` / `[E2]…[/E2]` markers added as special tokens); output
# is one of the 19 relation labels. Evaluated with accuracy, macro F1,
# per-relation P/R/F1 and a confusion matrix.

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
MODEL_DIR = ROOT / "models" / "generic" / "re" / "xlmr_generic_re"
REPORTS = ROOT / "reports" / "generic"
REPORTS.mkdir(parents=True, exist_ok=True)

CFG = {
    "model_name": "xlm-roberta-base",     # alt: "distilbert-base-multilingual-cased"
    "epochs": 2,                          # ↑ for a full run
    "batch_size": 16,
    "lr": 2e-5,
    "max_length": 256,
    "export_onnx": True,
}

# Reproducible configuration: ml/configs/relation_extraction.yaml and NEWSINTEL_RELATION_EXTRACTION_*
# env vars override the defaults above. No-ops if neither is present, so this
# notebook still runs standalone in a fresh Colab runtime.
try:
    from ml.common.config import apply_overrides
    CFG = apply_overrides("relation_extraction", CFG)
except Exception as exc:  # pragma: no cover - Colab without a checkout
    print(f"config, using in-file defaults ({exc})")
print(CFG)

# %% [markdown]
# ## Load dataset + label maps

# %%
from datasets import load_dataset

rel2id = json.load(open(PROCESSED / "re_label2id.json"))
id2rel = {int(k): v for k, v in json.load(open(PROCESSED / "re_id2label.json")).items()}

ds = load_dataset("json", data_files={
    "train": str(PROCESSED / "re_train.jsonl"),
    "valid": str(PROCESSED / "re_valid.jsonl"),
    "test": str(PROCESSED / "re_test.jsonl"),
})
print(ds)

# %% [markdown]
# ## Tokenizer with entity-marker special tokens

# %%
from transformers import AutoTokenizer

MARKERS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})

def preprocess(batch):
    enc = tokenizer(batch["marked_text"], truncation=True, max_length=CFG["max_length"])
    enc["labels"] = [rel2id[r] for r in batch["relation"]]
    return enc

tokenized = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)

# %% [markdown]
# ## Train

# %%
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

model = AutoModelForSequenceClassification.from_pretrained(
    CFG["model_name"], num_labels=len(rel2id), id2label=id2rel, label2id=rel2id)
model.resize_token_embeddings(len(tokenizer))  # room for the 4 marker tokens

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}

args = TrainingArguments(
    output_dir=str(MODEL_DIR / "checkpoints"),
    num_train_epochs=CFG["epochs"],
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"] * 2,
    learning_rate=CFG["lr"],
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    logging_steps=50,
    fp16=__import__("torch").cuda.is_available(),
    report_to="none",
    seed=13,
)
trainer = Trainer(model=model, args=args,
                  train_dataset=tokenized["train"], eval_dataset=tokenized["valid"],
                  data_collator=DataCollatorWithPadding(tokenizer),
                  compute_metrics=compute_metrics)
from ml.common.runlog import Run, backup_files, guard_model_dir, language_of

guard_model_dir(MODEL_DIR)
backup_files(REPORTS, ("re_*",))
run = Run("re", ROOT, CFG)
run.train(trainer)

# %% [markdown]
# ## Evaluate — accuracy, macro F1, per-relation report, confusion matrix

# %%
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

pred_out = trainer.predict(tokenized["test"])
y_pred = np.argmax(pred_out.predictions, axis=-1)
y_true = pred_out.label_ids
present = sorted(set(y_true) | set(y_pred))
names = [id2rel[i] for i in present]

print(f"accuracy {accuracy_score(y_true, y_pred):.4f}, "
      f"macro F1 {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
report = classification_report(y_true, y_pred, labels=present, target_names=names,
                               zero_division=0, output_dict=True)
rep_df = pd.DataFrame(report).T
rep_df.to_csv(REPORTS / "re_per_relation_metrics.csv")
print(classification_report(y_true, y_pred, labels=present, target_names=names, zero_division=0))

# %%
# Every test pair with its scores, plus per-language and per-source results.
exp = np.exp(pred_out.predictions - pred_out.predictions.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)
rows = [{"record_id": ex["record_id"], "article_id": ex["article_id"], "source": ex["source"],
         "lang": language_of(ex["text"]), "text": ex["text"], "head": ex["head_text"],
         "tail": ex["tail_text"], "gold": id2rel[int(g)], "pred": id2rel[int(p)],
         "probs": {id2rel[i]: round(float(x), 6) for i, x in enumerate(pr)}}
        for ex, g, p, pr in zip(ds["test"], y_true, y_pred, probs)]
run.predictions(rows)

def scores(subset):
    gold, pred = [r["gold"] for r in subset], [r["pred"] for r in subset]
    return {"pairs": len(subset), "accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
            "per_relation": classification_report(gold, pred, zero_division=0, output_dict=True)}

for field in ("lang", "source"):
    run.metrics("per_language_metrics.json" if field == "lang" else "per_source_metrics.json",
                {value: scores([r for r in rows if r[field] == value])
                 for value in sorted({r[field] for r in rows})})

# %%
import matplotlib.pyplot as plt

cm = confusion_matrix(y_true, y_pred, labels=present)
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(names)), names, rotation=90)
ax.set_yticks(range(len(names)), names)
ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title("RE confusion matrix")
fig.colorbar(im); fig.tight_layout()
fig.savefig(REPORTS / "re_confusion_matrix.png", dpi=120)
plt.show()

# %% [markdown]
# ## Save model

# %%
MODEL_DIR.mkdir(parents=True, exist_ok=True)
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
run.saved_model(MODEL_DIR)
json.dump({"config": CFG,
           "accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))},
          open(REPORTS / "re_test_metrics.json", "w"), indent=2)
print("saved model →", MODEL_DIR)

# %% [markdown]
# ## Inference helper — `predict_relation(text, head_text, tail_text)`

# %%
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

def mark(text, head, tail):
    hi, ti = text.find(head), text.find(tail)
    if hi < 0 or ti < 0:
        return None
    for start, length, tag in sorted([(hi, len(head), "E1"), (ti, len(tail), "E2")], reverse=True):
        text = text[:start] + f"[{tag}] " + text[start:start + length] + f" [/{tag}]" + text[start + length:]
    return text

def predict_relation(text, head_text, tail_text):
    """→ {'relation', 'score'} or None if either entity is absent from text."""
    marked = mark(text, head_text, tail_text)
    if marked is None:
        return None
    enc = tokenizer(marked, return_tensors="pt", truncation=True,
                    max_length=CFG["max_length"]).to(device)
    with torch.no_grad():
        probs = model(**enc).logits.softmax(-1)[0]
    i = int(probs.argmax())
    return {"relation": id2rel[i], "score": round(float(probs[i]), 4)}

demo = "সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত হয়েছেন।"
print(predict_relation(demo, "সংঘর্ষে", "সাভারে"))
print(predict_relation(demo, "সংঘর্ষে", "৩"))

# %% [markdown]
# ## Optional — ONNX export + INT8 quantization

# %%
if CFG["export_onnx"]:
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig

        onnx_dir = MODEL_DIR.parent / "xlmr_generic_re_onnx"
        ort_model = ORTModelForSequenceClassification.from_pretrained(str(MODEL_DIR), export=True)
        ort_model.save_pretrained(str(onnx_dir))
        tokenizer.save_pretrained(str(onnx_dir))

        quantizer = ORTQuantizer.from_pretrained(str(onnx_dir))
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=str(onnx_dir / "int8"), quantization_config=qconfig)
        print("ONNX + INT8 saved →", onnx_dir)
    except Exception as exc:
        print(f"ONNX export skipped ({exc}) — notebook 09 retries with more fallbacks")
