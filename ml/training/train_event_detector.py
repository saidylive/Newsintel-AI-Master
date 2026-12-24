# %% [markdown]
# # 13 — Generic Relevance Classifier (the pipeline's first gate)
#
# **Purpose:** a binary **relevant / not-relevant** document classifier — the
# first stage of the chain. It decides whether a document is worth running the
# rest of the pipeline on, LLM-free, at $0/doc. It **refines** the cheap
# keyword/embedding prefilter: the prefilter is high-recall/low-precision, this
# learned gate removes the false positives it let through.
#
# ```
# Document → [Relevance (this)] → Event-Type (nb10) → Evidence (nb12)
#          → NER (nb03) → Relation (nb05) → Knowledge Graph (nb06) → JSON (nb07)
# ```
#
# **Generic by design:** the label is read from a configurable column, so the
# same notebook trains any binary document-relevance task (support tickets vs
# noise, on-topic vs off-topic papers, contract vs non-contract …). Here the
# default silver is the Pass-1 `no_event` flag → *relevant = contains an event*.
#
# **Gate philosophy:** tuned for **recall** — dropping a real positive here is
# unrecoverable, whereas the downstream event-type/evidence stages fix precision.

# %%
import json, os
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")
DATA_DIR = f"{REPO_DIR}/data/staging"       # silver labels + article bodies
LLM_DIR = f"{REPO_DIR}/data/llm_calls"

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

MODEL_DIR = ROOT / "models" / "generic" / "relevance" / "xlmr_relevance"
REPORTS = ROOT / "reports" / "generic"
PROCESSED = ROOT / "data" / "generic" / "processed"
for d in (MODEL_DIR, REPORTS, PROCESSED):
    d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Hugging Face auth (Colab secret → `.env` fallback)
#
# Works on Colab and in a VS Code remote session: existing `HF_TOKEN` env →
# Colab secret → a `.env` file (`backend/.env` first — override `HF_ENV_FILE`).

# %%
def _resolve_hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"], "env"
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok, "colab-secret"
    except Exception:
        pass
    for c in (os.environ.get("HF_ENV_FILE"), f"{REPO_DIR}/backend/.env",
              f"{REPO_DIR}/.env", f"{REPO_DIR}/data/llm_calls/.env"):
        if c and Path(c).exists():
            for line in Path(c).read_text().splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN") and "=" in line:
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if tok:
                        return tok, c
    return None, None

_tok, _src = _resolve_hf_token()
if _tok:
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = _tok
    try:
        from huggingface_hub import login
        login(token=_tok, add_to_git_credential=False)
    except Exception as exc:
        print(f"hf login skipped ({exc}); token still set in env")
    print(f"HF_TOKEN loaded from {_src}")
else:
    print("no HF_TOKEN found — model/tokenizer still download (may be rate-limited)")

CFG = {
    "model_name": "xlm-roberta-base",     # alt: distilbert-base-multilingual-cased / Multilingual-MiniLM
    "epochs": 5,
    "batch_size": 64,           # L4 24GB: safe at seq 256 (bf16). Try 128 if it fits; drop to 32 on OOM
    "warmup_ratio": 0.06,       # matched to the larger batch
    "precision": "bf16",        # H100/A100 (auto-falls back to fp16)
    "lr": 3e-5,                    # scaled for the larger batch
    "max_length": 256,                    # title + lead is enough for relevance
    "recall_floor": 0.97,                 # gate keeps ≥97% of true positives; precision is maximised under that
    "fp16": True,
    "seed": 13,
    # ── retarget knobs (generic) ───────────────────────────────────────────
    "label_parquet": "*03_pass1_results.parquet",
    "label_col": "no_event",              # boolean column that defines the classes
    "positive_is_col_false": True,        # relevant = NOT no_event  (flip for other tasks)
}

# Reproducible configuration: ml/configs/event_detection.yaml and NEWSINTEL_EVENT_DETECTION_*
# env vars override the defaults above. No-ops if neither is present, so this
# notebook still runs standalone in a fresh Colab runtime.
try:
    from ml.common.config import apply_overrides
    CFG = apply_overrides("event_detection", CFG)
except Exception as exc:  # pragma: no cover - Colab without a checkout
    print(f"config, using in-file defaults ({exc})")
print(CFG)

# %% [markdown]
# ## Build the labeled set (binary) + text lookup

# %%
import numpy as np
import pandas as pd

def _first(glob_pat):
    hits = sorted(Path(DATA_DIR).glob(glob_pat)) if Path(DATA_DIR).exists() else []
    return hits[0] if hits else None

lab_path = _first(CFG["label_parquet"])
assert lab_path is not None, f"label parquet {CFG['label_parquet']} not found"
lab = pd.read_parquet(lab_path)
lab = lab[~lab["article_id"].astype(str).str.contains("dryrun", case=False, na=False)]

col = lab[CFG["label_col"]].astype(bool)
y = (~col if CFG["positive_is_col_false"] else col).astype(int).to_numpy()   # 1 = relevant
lab = lab.reset_index(drop=True)
print(f"labeled rows: {len(lab):,}  |  relevant: {int(y.sum()):,}  not: {int((1-y).sum()):,}")

# text lookup: prefilter bodies first, cleaned corpus for the remainder
need = set(lab["article_id"])
bodies = pd.read_parquet(_first("*02b_prefilter_results*.parquet"), columns=["article_id", "title", "body"])
bodies = bodies[bodies["article_id"].isin(need)]
missing = need - set(bodies["article_id"])
if missing:
    cl = _first("*02_cleaned*.parquet")
    if cl is not None:
        clb = pd.read_parquet(cl, columns=["article_id", "title", "body"])
        bodies = pd.concat([bodies, clb[clb["article_id"].isin(missing)]], ignore_index=True)
text_map = {r.article_id: f"{r.title or ''}\n{r.body or ''}".strip()
            for r in bodies.itertuples(index=False)}
has_text = lab["article_id"].isin(text_map)
lab, y = lab[has_text].reset_index(drop=True), y[has_text.to_numpy()]
texts = lab["article_id"].map(text_map).tolist()
print(f"with text: {len(texts):,}  (dropped no-body: {int((~has_text).sum()):,})")

# %% [markdown]
# ## Shared near-duplicate-safe split

# %%
from ml.common.runlog import Run, backup_files, guard_model_dir, language_of
from ml.common.splits import ArticleSplits, write_split_manifest

guard_model_dir(MODEL_DIR)
article_ids = lab["article_id"].astype(str).tolist()
article_splits = ArticleSplits.load_or_build(ROOT)
splits = article_splits.indices(article_ids)
backup_files(REPORTS, ("relevance_*",))
run = Run("relevance", ROOT, CFG)
write_split_manifest(run.dir, "relevance",
                     {n: [article_ids[i] for i in ix] for n, ix in splits.items()})
for n, ix in splits.items():
    print(f"{n}: {len(ix):,}  (relevant {int(y[ix].sum()):,} / not {int((1-y[ix]).sum()):,})")

# %% [markdown]
# ## Tokenize

# %%
from datasets import Dataset
from transformers import AutoTokenizer

try:
    tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
except Exception as exc:
    print(f"tokenizer for {CFG['model_name']} unavailable ({exc}); using xlm-roberta-base")
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

def make_ds(ix):
    d = Dataset.from_dict({"text": [texts[i] for i in ix], "labels": y[ix].tolist()})
    return d.map(lambda b: tokenizer(b["text"], truncation=True, max_length=CFG["max_length"]),
                 batched=True, remove_columns=["text"])

ds = {n: make_ds(ix) for n, ix in splits.items()}
print(ds["train"])

# %% [markdown]
# ## Model + class-weighted loss

# %%
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

model = AutoModelForSequenceClassification.from_pretrained(CFG["model_name"], num_labels=2)
w = len(splits["train"]) / (2 * np.bincount(y[splits["train"]]))
CLASS_WEIGHT = torch.tensor(w, dtype=torch.float32)
print("class weights (not, relevant):", [round(float(x), 3) for x in CLASS_WEIGHT])

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = F.cross_entropy(out.logits, labels, weight=CLASS_WEIGHT.to(out.logits.device))
        return (loss, out) if return_outputs else loss

from sklearn.metrics import f1_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"f1": f1_score(labels, logits.argmax(-1), zero_division=0)}

# %% [markdown]
# ## Train

# %%
# Precision: bf16 on capable GPUs (H100/A100), else fp16; TF32 speeds fp32 matmuls.
_cuda = torch.cuda.is_available()
_bf16 = _cuda and CFG.get("precision") == "bf16" and torch.cuda.is_bf16_supported()
_fp16 = _cuda and not _bf16
if _cuda:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print(f"precision: {'bf16' if _bf16 else 'fp16' if _fp16 else 'fp32'} | tf32: {_cuda}")

# Warmup as a step count: newer transformers releases dropped `warmup_ratio`.
steps_per_epoch = -(-len(ds["train"]) // CFG["batch_size"])
warmup_steps = int(CFG.get("warmup_ratio", 0.0) * CFG["epochs"] * steps_per_epoch)

args = TrainingArguments(
    output_dir=str(MODEL_DIR / "checkpoints"),
    num_train_epochs=CFG["epochs"],
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"] * 2,
    learning_rate=CFG["lr"],
    warmup_steps=warmup_steps,
    bf16=_bf16, fp16=_fp16, tf32=_cuda,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=50,
    report_to="none",
    seed=CFG["seed"],
)
trainer = WeightedTrainer(
    model=model, args=args,
    train_dataset=ds["train"], eval_dataset=ds["valid"],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics)
run.train(trainer)

# %% [markdown]
# ## Threshold for the recall floor (validation)
#
# Pick the highest probability threshold whose validation recall still meets
# `recall_floor` — that maximises precision while keeping the gate from dropping
# real positives.

# %%
def sigmoid_scores(dataset):
    logits = trainer.predict(dataset).predictions
    return torch.softmax(torch.tensor(logits), -1)[:, 1].numpy()

from sklearn.metrics import precision_recall_curve

val_p = sigmoid_scores(ds["valid"])
val_y = y[splits["valid"]]
prec, rec, thr = precision_recall_curve(val_y, val_p)
ok = np.where(rec[:-1] >= CFG["recall_floor"])[0]
threshold = float(thr[ok[-1]]) if len(ok) else 0.5     # highest thr meeting the recall floor
print(f"threshold={threshold:.3f}  (val recall≥{CFG['recall_floor']}, "
      f"precision there ≈ {prec[ok[-1]]:.3f})" if len(ok) else "recall floor unreachable — thr=0.5")
json.dump({"threshold": threshold, "recall_floor": CFG["recall_floor"]},
          open(MODEL_DIR / "relevance_threshold.json", "w"), indent=2)

# %% [markdown]
# ## Test evaluation — P/R/F1, ROC-AUC, PR-AUC, confusion

# %%
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score)
import matplotlib.pyplot as plt

test_p = sigmoid_scores(ds["test"])
test_y = y[splits["test"]]
test_pred = (test_p >= threshold).astype(int)

print(classification_report(test_y, test_pred, target_names=["not_relevant", "relevant"], digits=3))
roc, pr = roc_auc_score(test_y, test_p), average_precision_score(test_y, test_p)
print(f"ROC-AUC {roc:.3f}   PR-AUC {pr:.3f}   (threshold {threshold:.3f})")

cm = confusion_matrix(test_y, test_pred)
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.imshow(cm, cmap="Blues"); ax.set_xticks([0, 1], ["not", "rel"]); ax.set_yticks([0, 1], ["not", "rel"])
for (r, c), v in np.ndenumerate(cm):
    ax.text(c, r, str(v), ha="center", va="center")
ax.set_xlabel("pred"); ax.set_ylabel("gold"); fig.tight_layout()
fig.savefig(REPORTS / "relevance_confusion.png", dpi=120); plt.show()

from sklearn.metrics import precision_score, recall_score
metrics = {"threshold": threshold, "roc_auc": float(roc), "pr_auc": float(pr),
           "precision": float(precision_score(test_y, test_pred, zero_division=0)),
           "recall": float(recall_score(test_y, test_pred, zero_division=0)),
           "f1": float(f1_score(test_y, test_pred, zero_division=0)), "config": CFG}
json.dump(metrics, open(REPORTS / "relevance_metrics.json", "w"), indent=2, default=str)

def records(name, probs):
    return [{"article_id": article_ids[i], "language": language_of(texts[i]), "text": texts[i],
             "gold": int(y[i]), "p_relevant": float(p), "pred": int(p >= threshold)}
            for i, p in zip(splits[name], probs)]

run.predictions(records("valid", val_p), "valid_predictions.jsonl")
run.predictions(records("test", test_p))
langs = np.array([language_of(texts[i]) for i in splits["test"]])
run.metrics("per_language_metrics.json", {
    lang: {"support": int((langs == lang).sum()),
           "precision": float(precision_score(test_y[langs == lang], test_pred[langs == lang], zero_division=0)),
           "recall": float(recall_score(test_y[langs == lang], test_pred[langs == lang], zero_division=0)),
           "f1": float(f1_score(test_y[langs == lang], test_pred[langs == lang], zero_division=0))}
    for lang in sorted(set(langs))})

# %% [markdown]
# ## Save + inference helper

# %%
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
run.saved_model(MODEL_DIR)
print("saved →", MODEL_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

def predict_relevance(text):
    """→ {'p_relevant': float, 'is_relevant': bool} for a document string."""
    enc = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=CFG["max_length"]).to(device)
    with torch.no_grad():
        p = float(torch.softmax(model(**enc).logits, -1)[0, 1])
    return {"p_relevant": round(p, 4), "is_relevant": p >= threshold}

for demo in ["সাভারে বাস ও ট্রাকের সংঘর্ষে ৩ জন নিহত হয়েছেন।",
             "The finance ministry revised its quarterly growth forecast upward."]:
    print(demo, "→", predict_relevance(demo))

# %% [markdown]
# ## Score the prefilter set → `relevance_scores.parquet`
#
# The gate's verdict for every candidate document; the event-type classifier
# (nb10) and the pipeline (nb07) can read this to skip non-relevant docs.

# %%
from tqdm.auto import tqdm

pre = pd.read_parquet(_first("*02b_prefilter_results*.parquet"), columns=["article_id", "title", "body"])
doc_texts = (pre["title"].fillna("") + "\n" + pre["body"].fillna("")).str.strip().tolist()
p_rel = np.zeros(len(doc_texts), dtype="float32")
B = 64
for s in tqdm(range(0, len(doc_texts), B), desc="score"):
    enc = tokenizer(doc_texts[s:s + B], return_tensors="pt", truncation=True,
                    max_length=CFG["max_length"], padding=True).to(device)
    with torch.no_grad():
        p_rel[s:s + B] = torch.softmax(model(**enc).logits, -1)[:, 1].cpu().numpy()

scores = pd.DataFrame({"article_id": pre["article_id"], "p_relevant": p_rel,
                       "is_relevant": p_rel >= threshold})
scores.to_parquet(PROCESSED / "relevance_scores.parquet", index=False)
n_rel = int(scores["is_relevant"].sum())
print(f"scored {len(scores):,} → {PROCESSED/'relevance_scores.parquet'}")
print(f"relevant: {n_rel:,} ({100*n_rel/len(scores):.1f}%) at threshold {threshold:.3f}")

# %% [markdown]
# ## ONNX + INT8 export (CPU deployment)
#
# `torch.onnx` (legacy exporter, `dynamo=False`) + `onnxruntime` dynamic
# quantization — no `optimum` (which crashes importing FLAX_WEIGHTS_NAME on
# current Colab). INT8 is best-effort; the fp32 ONNX still ships if it fails.

# %%
onnx_dir = MODEL_DIR.parent / (MODEL_DIR.name + "_onnx")
onnx_dir.mkdir(parents=True, exist_ok=True)
onnx_path, int8_path = onnx_dir / "model.onnx", onnx_dir / "model_int8.onnx"
try:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=False)
    import onnx  # noqa: F401

    class _LogitsOnly(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    _wrapped = _LogitsOnly(model.to("cpu")).eval()
    _dummy = tokenizer("example document text", return_tensors="pt",
                       truncation=True, max_length=CFG["max_length"])
    torch.onnx.export(
        _wrapped, (_dummy["input_ids"], _dummy["attention_mask"]), str(onnx_path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=14, do_constant_folding=True, dynamo=False)
    print("ONNX (fp32) →", onnx_path)
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
        print(f"INT8 → {int8_path}  ({int8_path.stat().st_size / 1e6:.0f} MB)")
    except Exception as exc:
        print(f"INT8 quantization skipped ({exc}) — fp32 ONNX still saved")
    tokenizer.save_pretrained(str(onnx_dir))
except Exception as exc:
    print(f"ONNX export skipped ({exc})")
finally:
    try:
        model.to(device)
    except Exception:
        pass

# %% [markdown]
# ## The complete chain
#
# ```
# Document
#   → Relevance (nb13, this)      keep only relevant docs
#   → Event-Type (nb10)           tag accident/disaster/crime
#   → Evidence Selector (nb12)    pick target-relevant sentences
#   → NER (nb03) → Relation (nb05) → Knowledge Graph (nb06) → JSON (nb07)
#   → Vector Store + SQL + Graph  → RAG / Analytics / Copilot
# ```
# All stages are LLM-free and share the `data/generic` / `models/generic`
# conventions. Downstream notebooks read `relevance_scores.parquet` and
# `event_type_scores.parquet` to process only what matters.

# %%
print(f"done — relevance F1 {metrics['f1']:.3f}, recall {metrics['recall']:.3f}, "
      f"ROC-AUC {roc:.3f}. Gate keeps {n_rel:,}/{len(scores):,} candidates.")
