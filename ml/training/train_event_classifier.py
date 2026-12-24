# %% [markdown]
# # 10 — Event-Type Classifier (multi-label XLM-R, LLM-free)
#
# **Purpose:** the reliable typing head the pipeline was missing. A fine-tuned
# **multi-label XLM-R** that tags each article with any of **3 event types**
# — `accident`, `disaster`, `crime` — or none. Trained on the **Pass-1 LLM
# silver labels** (`03_pass1_results.parquet` → `has_*` flags), so production
# typing costs $0. Replaces both the legacy frozen-embedding classifier and
# notebook 07's keyword `detect_event_type`.
#
# **Design (why multi-label, not softmax):**
# - 3 independent **sigmoid heads** → an article can be crime *and* accident,
#   and "no event" is simply all heads below threshold (`is_event = any head`).
# - **`no_event` articles train as all-zeros** — the Stage-A prefilter is
#   high-recall/low-precision, so the 46k it passes still contain many
#   non-events; the model must learn to fire *nothing* on them.
# - `crop_report` is **dropped** (only 57 silver examples — below the learnable
#   floor); crop-only articles are excluded from training and score as "none".
#
# Scores the full 46k prefilter set → `event_type_scores.parquet`, which
# notebook 07 consumes for typing.

# %%
import json, os
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")
DATA_DIR = f"{REPO_DIR}/data/staging"      # Pass-1 silver labels + article bodies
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

MODEL_DIR = ROOT / "models" / "generic" / "event_type" / "xlmr_event_type"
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
    "model_name": "xlm-roberta-base",     # alt: "distilbert-base-multilingual-cased"
    "epochs": 5,
    "batch_size": 64,           # L4 24GB: safe at seq 256 (bf16). Try 128 if it fits; drop to 32 on OOM
    "warmup_ratio": 0.06,       # matched to the larger batch
    "precision": "bf16",        # H100/A100 (auto-falls back to fp16)
    "lr": 3e-5,                    # scaled for the larger batch
    "max_length": 256,                    # title + lead; event type is usually clear early.
                                          # ↑ to 512 later if eval shows type buried deeper.
    "pos_weight_cap": 10.0,               # caps the BCE up-weight for the rarer class (disaster)
    "seed": 13,
}

# Reproducible configuration: ml/configs/event_classification.yaml and NEWSINTEL_EVENT_CLASSIFICATION_*
# env vars override the defaults above. No-ops if neither is present, so this
# notebook still runs standalone in a fresh Colab runtime.
try:
    from ml.common.config import apply_overrides
    CFG = apply_overrides("event_classification", CFG)
except Exception as exc:  # pragma: no cover - Colab without a checkout
    print(f"config, using in-file defaults ({exc})")
LABELS = ["accident", "disaster", "crime"]
print(CFG, "\nlabels:", LABELS)

# %% [markdown]
# ## Build the multi-label dataset from Pass-1 silver
#
# Keep: `no_event` rows (all-zero negatives) + rows with any target type.
# Drop: crop-only rows (out of scope). Text = `title + body` from the prefilter
# parquet, falling back to the cleaned corpus for the ~7% not covered there.

# %%
import numpy as np
import pandas as pd

def _first(glob_pat):
    hits = sorted(Path(DATA_DIR).glob(glob_pat)) if Path(DATA_DIR).exists() else []
    return hits[0] if hits else None

p1_path = _first("*03_pass1_results.parquet")
assert p1_path is not None, "03_pass1_results.parquet not found — run the staging Pass-1 first"
p1 = pd.read_parquet(p1_path)
p1 = p1[~p1["article_id"].astype(str).str.contains("dryrun", case=False, na=False)]

TARGET_FLAGS = ["has_accident", "has_disaster", "has_crime"]   # aligned to LABELS order
p1["is_target"] = p1[TARGET_FLAGS].any(axis=1)
# no_event → all-zero negatives; target rows → their labels; crop-only → dropped
kept = p1[p1["no_event"] | p1["is_target"]].copy()
y = kept[TARGET_FLAGS].astype(int).to_numpy()
print(f"pass-1 rows: {len(p1):,}  →  kept: {len(kept):,}  "
      f"(dropped crop-only / unlabeled: {len(p1) - len(kept):,})")
print("positives per label:", {l: int(y[:, i].sum()) for i, l in enumerate(LABELS)})
print("all-zero (no_event) negatives:", int((y.sum(1) == 0).sum()))

# text lookup: prefilter bodies first, cleaned corpus for the remainder
need = set(kept["article_id"])
pref = _first("*02b_prefilter_results.parquet")
bodies = pd.read_parquet(pref, columns=["article_id", "title", "body"])
bodies = bodies[bodies["article_id"].isin(need)]
missing = need - set(bodies["article_id"])
if missing:
    cl = _first("*02_cleaned*.parquet")
    if cl is not None:
        clb = pd.read_parquet(cl, columns=["article_id", "title", "body"])
        bodies = pd.concat([bodies, clb[clb["article_id"].isin(missing)]], ignore_index=True)
text_map = {r.article_id: (f"{r.title or ''}\n{r.body or ''}").strip()
            for r in bodies.itertuples(index=False)}

has_text = kept["article_id"].isin(text_map)
kept, y = kept[has_text].reset_index(drop=True), y[has_text.to_numpy()]
kept["text"] = kept["article_id"].map(text_map)
print(f"with text: {len(kept):,}  (dropped no-body: {int((~has_text).sum()):,})")

# %% [markdown]
# ## Shared near-duplicate-safe split
#
# The same article table every model uses, so a test article is never training
# data anywhere else in the chain.

# %%
from ml.common.runlog import Run, backup_files, guard_model_dir, language_of
from ml.common.splits import ArticleSplits, write_split_manifest

guard_model_dir(MODEL_DIR)
article_ids = kept["article_id"].astype(str).tolist()
article_splits = ArticleSplits.load_or_build(ROOT)
splits = article_splits.indices(article_ids)
backup_files(REPORTS, ("event_type_*",))
run = Run("event_type", ROOT, CFG)
write_split_manifest(run.dir, "event_type",
                     {n: [article_ids[i] for i in ix] for n, ix in splits.items()})
for name, ix in splits.items():
    print(f"{name}: {len(ix):,}  " + str({l: int(y[ix, i].sum()) for i, l in enumerate(LABELS)}))

# %% [markdown]
# ## Tokenize

# %%
from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])

def make_ds(ix):
    d = Dataset.from_dict({"text": kept["text"].to_numpy()[ix].tolist(),
                           "labels": y[ix].astype("float32").tolist()})
    return d.map(lambda b: tokenizer(b["text"], truncation=True, max_length=CFG["max_length"]),
                 batched=True, remove_columns=["text"])

ds = {name: make_ds(ix) for name, ix in splits.items()}
print(ds["train"])

# %% [markdown]
# ## Model + class-weighted BCE
#
# `problem_type="multi_label_classification"` gives sigmoid + BCE. We override
# the loss to inject **`pos_weight`** (= neg/pos per label, capped) so the
# rarer `disaster` head isn't drowned out — the only imbalance lever needed
# now that crop_report is gone.

# %%
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

pos = y[splits["train"]].sum(0)
neg = len(splits["train"]) - pos
POS_WEIGHT = torch.tensor(np.minimum(neg / np.maximum(pos, 1), CFG["pos_weight_cap"]),
                          dtype=torch.float32)
print("pos_weight per label:", {l: round(float(POS_WEIGHT[i]), 2) for i, l in enumerate(LABELS)})

model = AutoModelForSequenceClassification.from_pretrained(
    CFG["model_name"], num_labels=len(LABELS),
    problem_type="multi_label_classification",
    id2label={i: l for i, l in enumerate(LABELS)},
    label2id={l: i for i, l in enumerate(LABELS)})

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").float()
        outputs = model(**inputs)
        loss = F.binary_cross_entropy_with_logits(
            outputs.logits, labels, pos_weight=POS_WEIGHT.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss

from sklearn.metrics import f1_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
    return {"micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}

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
    metric_for_best_model="macro_f1",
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
# ## Per-class threshold tuning (on validation)
#
# Sigmoid heads don't have to fire at 0.5. Sweep each label's threshold for max
# F1 on validation; the dashboard can later raise these for higher precision.

# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

val_logits = trainer.predict(ds["valid"]).predictions
val_prob = sigmoid(val_logits)
val_y = y[splits["valid"]]

thresholds = {}
for i, lab in enumerate(LABELS):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 33):
        f1 = f1_score(val_y[:, i], (val_prob[:, i] >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    thresholds[lab] = round(best_t, 3)
    print(f"{lab:<10} threshold={thresholds[lab]:.3f}  val_f1={best_f1:.3f}")
json.dump(thresholds, open(MODEL_DIR / "event_type_thresholds.json", "w"), indent=2)

# %% [markdown]
# ## Evaluate on test — per-label + relevance + confusions

# %%
from sklearn.metrics import classification_report, precision_recall_fscore_support

test_prob = sigmoid(trainer.predict(ds["test"]).predictions)
test_y = y[splits["test"]]
thr = np.array([thresholds[l] for l in LABELS])
test_pred = (test_prob >= thr).astype(int)

print("per-label (tuned thresholds):")
print(classification_report(test_y, test_pred, target_names=LABELS, zero_division=0))

# relevance: is_event = any head fires
gold_evt = (test_y.sum(1) > 0).astype(int)
pred_evt = (test_pred.sum(1) > 0).astype(int)
p, r, f, _ = precision_recall_fscore_support(gold_evt, pred_evt, average="binary", zero_division=0)
print(f"is_event relevance: precision {p:.3f}  recall {r:.3f}  F1 {f:.3f}")

# known confusions on single-type articles: gold one type vs predicted dominant
single = test_y.sum(1) == 1
dom_gold = np.array(LABELS)[test_y[single].argmax(1)]
dom_pred = np.where(test_pred[single].sum(1) > 0,
                    np.array(LABELS)[test_prob[single].argmax(1)], "none")
print("\ndominant-type confusion (single-type gold):")
print(pd.crosstab(pd.Series(dom_gold, name="gold"), pd.Series(dom_pred, name="pred")))

metrics = {"labels": LABELS, "thresholds": thresholds,
           "macro_f1": float(f1_score(test_y, test_pred, average="macro", zero_division=0)),
           "micro_f1": float(f1_score(test_y, test_pred, average="micro", zero_division=0)),
           "is_event": {"precision": float(p), "recall": float(r), "f1": float(f)},
           "config": CFG}
json.dump(metrics, open(REPORTS / "event_type_metrics.json", "w"), indent=2)

all_texts = kept["text"].tolist()

def records(name, probs):
    return [{"article_id": article_ids[i], "language": language_of(all_texts[i]),
             "text": all_texts[i], "labels": LABELS, "gold": y[i].tolist(),
             "probs": [float(x) for x in p], "pred": (p >= thr).astype(int).tolist()}
            for i, p in zip(splits[name], probs)]

run.predictions(records("valid", val_prob), "valid_predictions.jsonl")
run.predictions(records("test", test_prob))
run.metrics("per_class_metrics.json", classification_report(
    test_y, test_pred, target_names=LABELS, zero_division=0, output_dict=True))
langs = np.array([language_of(all_texts[i]) for i in splits["test"]])
run.metrics("per_language_metrics.json", {
    lang: {"support": int((langs == lang).sum()),
           "macro_f1": float(f1_score(test_y[langs == lang], test_pred[langs == lang], average="macro", zero_division=0)),
           "micro_f1": float(f1_score(test_y[langs == lang], test_pred[langs == lang], average="micro", zero_division=0))}
    for lang in sorted(set(langs))})

# %% [markdown]
# ## Save model + inference helper

# %%
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
run.saved_model(MODEL_DIR)
print("saved →", MODEL_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

def predict_types(text):
    """→ {'accident':p,'disaster':p,'crime':p, 'types':[...], 'is_event':bool}."""
    enc = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=CFG["max_length"]).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(**enc).logits)[0].cpu().numpy()
    out = {l: round(float(prob[i]), 4) for i, l in enumerate(LABELS)}
    types = [l for i, l in enumerate(LABELS) if prob[i] >= thresholds[l]]
    return {**out, "types": types, "is_event": bool(types)}

for demo in ["সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত হয়েছেন।",
             "A cyclone battered the coast, flooding thousands of homes.",
             "Police arrested three men over a robbery in Dhaka.",
             "The finance ministry revised its annual growth forecast."]:
    print(demo, "→", predict_types(demo))

# %% [markdown]
# ## Score the 46k prefilter set → `event_type_scores.parquet`
#
# This is what notebook 07 reads to type articles (no keyword guessing). Batched
# GPU inference over the full prefilter survivors.

# %%
from tqdm.auto import tqdm

pre = pd.read_parquet(_first("*02b_prefilter_results.parquet"), columns=["article_id", "title", "body"])
texts = (pre["title"].fillna("") + "\n" + pre["body"].fillna("")).str.strip().tolist()
ids = pre["article_id"].tolist()

probs = np.zeros((len(texts), len(LABELS)), dtype="float32")
B = 64
for s in tqdm(range(0, len(texts), B), desc="score 46k"):
    enc = tokenizer(texts[s:s + B], return_tensors="pt", truncation=True,
                    max_length=CFG["max_length"], padding=True).to(device)
    with torch.no_grad():
        probs[s:s + B] = torch.sigmoid(model(**enc).logits).cpu().numpy()

fired = probs >= thr
scores = pd.DataFrame({"article_id": ids})
for i, lab in enumerate(LABELS):
    scores[f"p_{lab}"] = probs[:, i]
scores["predicted_types"] = [[LABELS[i] for i in np.where(row)[0]] for row in fired]
scores["is_event"] = fired.any(1)
scores.to_parquet(PROCESSED / "event_type_scores.parquet", index=False)

n_evt = int(scores["is_event"].sum())
print(f"scored {len(scores):,} prefilter articles → {PROCESSED/'event_type_scores.parquet'}")
print(f"predicted events: {n_evt:,} ({100*n_evt/len(scores):.1f}%)")
print("per-type volume:", {l: int(fired[:, i].sum()) for i, l in enumerate(LABELS)})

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
# ## Sanity checks

# %%
assert (scores[[f"p_{l}" for l in LABELS]].to_numpy() >= 0).all()
assert metrics["macro_f1"] > 0.5, "macro-F1 below 0.5 — inspect confusions / raise epochs"
print(f"OK — macro-F1 {metrics['macro_f1']:.3f}, is_event F1 {metrics['is_event']['f1']:.3f}. "
      f"Notebook 07 will read event_type_scores.parquet for typing.")
