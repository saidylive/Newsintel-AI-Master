# %% [markdown]
# # 12 — Train Generic Target-Conditioned Sentence-Evidence Model
#
# **Purpose:** train a **target-conditioned evidence selector**:
# `(target, candidate sentence) → evidence score`. The condition and the
# sentence are encoded as a text *pair*, so the model generalises across
# domains (news, reports, research, legal, RAG re-ranking, KG evidence linking).
#
# ```
# text_a = "type: {target_type} | target: {target} | need: {target_description} | event: {event_type}"
# text_b = candidate sentence
# → [CLS] text_a [SEP] text_b [SEP] → P(evidence)
# ```
#
# Evaluated both as **classification** (P/R/F1, ROC-AUC, PR-AUC) and, more
# importantly for retrieval, as **ranking** (Recall@k, MRR, nDCG@5) — because in
# production you rank a document's sentences per target and take the top-k.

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
PROCESSED = ROOT / "data" / "generic" / "processed"
MODEL_DIR = ROOT / "models" / "generic" / "evidence" / "evidence_selector"
REPORTS = ROOT / "reports" / "generic"
ARTIFACTS = ROOT / "artifacts" / "generic"
for d in (MODEL_DIR, REPORTS, ARTIFACTS):
    d.mkdir(parents=True, exist_ok=True)

CFG = {
    "model_name": "xlm-roberta-base",   # stronger on Bengali than MiniLM (which lagged badly on bn).
    # alts: "microsoft/Multilingual-MiniLM-L12-H384" (smaller/faster), "distilbert-base-multilingual-cased"
    "epochs": 3,
    "batch_size": 16,           # xlm-r base is larger than MiniLM — halve the batch
    "grad_accum": 2,            # …and accumulate to keep the effective batch ~32
    "lr": 2e-5,
    "max_length": 192,          # target condition is short; sentences are short
    "fp16": True,
    "grad_checkpointing": False,
    "early_stopping_patience": 2,
    "export_onnx": True,
    "seed": 13,
    # ── imbalance fixes (Re-DocRED English pairs otherwise dominate ~76%) ────
    "balance_sources": True,    # oversample minority sources (newsintel / bn) during training
    "drop_target_types": [],    # e.g. ["EVENT"] to drop the fuzzy event-level target
}
print(CFG)

# %% [markdown]
# ## Load the target-conditioned dataset

# %%
from datasets import load_dataset

files = {s: str(PROCESSED / f"evidence_{s}.jsonl") for s in ("train", "valid", "test")}
for s, f in files.items():
    assert Path(f).exists(), f"missing {f} — run notebook 11 first"
ds = load_dataset("json", data_files=files)
if CFG["drop_target_types"]:
    ds = ds.filter(lambda ex: ex["target_type"] not in CFG["drop_target_types"])
    print("dropped target types", CFG["drop_target_types"])
print(ds)

def build_pair(ex):
    """The two text segments encoded as a pair (condition, candidate sentence)."""
    cond = (f"type: {ex['target_type']} | target: {ex['target']} | "
            f"need: {ex['target_description']} | event: {ex.get('event_type', '')}")
    return {"text_a": cond, "text_b": ex["sentence"]}

ds = ds.map(build_pair)

# %% [markdown]
# ## Tokenize (text pair)

# %%
from transformers import AutoTokenizer

# Multilingual-MiniLM reuses XLM-R's SentencePiece tokenizer but its HF repo may
# not ship tokenizer files → fall back to the xlm-roberta-base tokenizer (correct
# vocab for that checkpoint). distilbert/xlm-r checkpoints load directly.
try:
    tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
except Exception as exc:
    print(f"tokenizer for {CFG['model_name']} unavailable ({exc}); using xlm-roberta-base tokenizer")
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

def tokenize(batch):
    enc = tokenizer(batch["text_a"], batch["text_b"], truncation=True,
                    max_length=CFG["max_length"])
    enc["labels"] = batch["label"]
    return enc

keep = ds["train"].column_names
tok = ds.map(tokenize, batched=True, remove_columns=keep)

# %% [markdown]
# ## Model + weighted loss
#
# Positives are ~25% (1:3), so we weight the loss to avoid a lazy majority-class
# fit. FP16 / gradient accumulation / gradient checkpointing / early stopping are
# all wired through `CFG`.

# %%
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          Trainer, TrainingArguments, EarlyStoppingCallback)

model = AutoModelForSequenceClassification.from_pretrained(CFG["model_name"], num_labels=2)
if CFG["grad_checkpointing"]:
    model.gradient_checkpointing_enable()

train_labels = np.array(ds["train"]["label"])
w = len(train_labels) / (2 * np.bincount(train_labels))    # inverse-frequency (class balance)
CLASS_WEIGHT = torch.tensor(w, dtype=torch.float32)
print("class weights (not_evidence, evidence):", [round(float(x), 3) for x in CLASS_WEIGHT])

# Source balance: oversample rows from under-represented sources so English
# Re-DocRED (which was ~76% of rows) can't dominate over NewsIntel / Bengali.
from collections import Counter
SAMPLE_WEIGHTS = None
if CFG["balance_sources"]:
    src = ds["train"]["source"]
    scnt = Counter(src)
    SAMPLE_WEIGHTS = [1.0 / scnt[s] for s in src]          # inverse source frequency
    print("source counts:", dict(scnt), "→ balancing sampler on")

from torch.utils.data import WeightedRandomSampler, DataLoader

class WeightedTrainer(Trainer):
    def __init__(self, *a, sample_weights=None, **kw):
        super().__init__(*a, **kw)
        self._sample_weights = sample_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = F.cross_entropy(out.logits, labels, weight=CLASS_WEIGHT.to(out.logits.device))
        return (loss, out) if return_outputs else loss

    def get_train_dataloader(self):
        if not self._sample_weights:
            return super().get_train_dataloader()
        sampler = WeightedRandomSampler(self._sample_weights,
                                        num_samples=len(self._sample_weights), replacement=True)
        return DataLoader(self.train_dataset, batch_size=self.args.train_batch_size,
                          sampler=sampler, collate_fn=self.data_collator,
                          num_workers=self.args.dataloader_num_workers,
                          pin_memory=self.args.dataloader_pin_memory,
                          drop_last=self.args.dataloader_drop_last)

from sklearn.metrics import f1_score, precision_score, recall_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"f1": f1_score(labels, preds, zero_division=0),
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0)}

# %% [markdown]
# ## Train

# %%
args = TrainingArguments(
    output_dir=str(MODEL_DIR / "checkpoints"),
    num_train_epochs=CFG["epochs"],
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"] * 2,
    gradient_accumulation_steps=CFG["grad_accum"],
    learning_rate=CFG["lr"],
    fp16=CFG["fp16"] and torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=100,
    report_to="none",
    seed=CFG["seed"],
)
trainer = WeightedTrainer(
    model=model, args=args,
    train_dataset=tok["train"], eval_dataset=tok["valid"],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    sample_weights=SAMPLE_WEIGHTS,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=CFG["early_stopping_patience"])])
trainer.train()

# %% [markdown]
# ## Classification evaluation

# %%
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score)
import matplotlib.pyplot as plt

pred_out = trainer.predict(tok["test"])
probs = torch.softmax(torch.tensor(pred_out.predictions), -1)[:, 1].numpy()
y_true = pred_out.label_ids
y_pred = (probs >= 0.5).astype(int)

print(classification_report(y_true, y_pred, target_names=["not_evidence", "evidence"], digits=3))
roc = roc_auc_score(y_true, probs)
pr = average_precision_score(y_true, probs)
print(f"ROC-AUC {roc:.3f}   PR-AUC {pr:.3f}")

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues"); ax.set_xticks([0, 1], ["not_ev", "ev"]); ax.set_yticks([0, 1], ["not_ev", "ev"])
for (r, c), v in np.ndenumerate(cm):
    ax.text(c, r, str(v), ha="center", va="center")
ax.set_xlabel("pred"); ax.set_ylabel("gold"); fig.tight_layout()
fig.savefig(REPORTS / "evidence_confusion.png", dpi=120); plt.show()

# %% [markdown]
# ## Ranking evaluation — Recall@k, MRR, nDCG@5
#
# Group the test set by **(document, target)**; within each group rank sentences
# by evidence probability and score against the gold positives. This is the
# metric that actually reflects production use (top-k retrieval per target).

# %%
from collections import defaultdict

groups = defaultdict(list)
group_meta = {}
for i, ex in enumerate(ds["test"]):
    key = (ex["document_id"], ex["target_type"], ex["target"])
    groups[key].append((probs[i], ex["label"]))
    group_meta[key] = (ex["source"], ex["target_type"])

def dcg(rels):
    return sum(r / np.log2(k + 2) for k, r in enumerate(rels))

def rank_group(grp):
    labels = [l for _, l in sorted(grp, key=lambda x: -x[0])]
    n_pos = sum(labels)
    r = {f"recall@{k}": (sum(labels[:k]) / min(n_pos, k) if n_pos else 0.0) for k in (1, 3, 5)}
    first = next((i for i, l in enumerate(labels) if l), None)
    r["mrr"] = 1.0 / (first + 1) if first is not None else 0.0
    ideal = dcg(sorted(labels, reverse=True)[:5])
    r["ndcg@5"] = dcg(labels[:5]) / ideal if ideal else 0.0
    return r

RANK_KEYS = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"]

def aggregate(keys):
    """Mean ranking metrics over a set of valid (document, target) groups."""
    per = [rank_group(groups[k]) for k in keys]
    return {m: round(float(np.mean([p[m] for p in per])), 3) for m in RANK_KEYS} if per else None

valid = [k for k, g in groups.items() if any(l for _, l in g) and len(g) >= 2]
ranking = aggregate(valid)
print(f"ranking over {len(valid):,} (document, target) groups — OVERALL:\n  {ranking}")

# Per source and per target_type — this is where NewsIntel/Bengali quality shows,
# instead of being masked by the large English Re-DocRED slice.
print("\nranking by source:")
by_src = defaultdict(list)
for k in valid:
    by_src[group_meta[k][0]].append(k)
ranking_by_source = {}
for s, ks in sorted(by_src.items()):
    ranking_by_source[s] = aggregate(ks)
    print(f"  {s:<12} n={len(ks):<6} {ranking_by_source[s]}")

print("\nranking by target_type:")
by_tt = defaultdict(list)
for k in valid:
    by_tt[group_meta[k][1]].append(k)
ranking_by_target = {}
for t, ks in sorted(by_tt.items()):
    ranking_by_target[t] = aggregate(ks)
    print(f"  {t:<12} n={len(ks):<6} {ranking_by_target[t]}")

# %% [markdown]
# ## Error analysis — top FP/FN, per target type / dataset / language

# %%
import pandas as pd

test = ds["test"]
err = pd.DataFrame({"prob": probs, "gold": y_true, "pred": y_pred,
                    "target_type": test["target_type"], "source": test["source"],
                    "language": test["language"], "target": test["target"],
                    "sentence": test["sentence"]})
err.to_parquet(REPORTS / "evidence_test_predictions.parquet", index=False)

print("Top false positives (confident but wrong):")
for _, r in err[(err.gold == 0) & (err.pred == 1)].nlargest(5, "prob").iterrows():
    print(f"  {r.prob:.2f} [{r.source}/{r.target_type}] {r.target!r} :: {r.sentence[:70]!r}")
print("\nTop false negatives (missed evidence):")
for _, r in err[(err.gold == 1) & (err.pred == 0)].nsmallest(5, "prob").iterrows():
    print(f"  {r.prob:.2f} [{r.source}/{r.target_type}] {r.target!r} :: {r.sentence[:70]!r}")

def _slice_f1(col):
    return (err.groupby(col).apply(
        lambda g: pd.Series({"f1": f1_score(g.gold, g.pred, zero_division=0), "n": len(g)}),
        include_groups=False).round(3))

print("\nby target_type:\n", _slice_f1("target_type"))
print("\nby source:\n", _slice_f1("source"))
print("\nby language:\n", _slice_f1("language"))

# ── NewsIntel-only slice: the domain that actually matters, no longer masked ──
from sklearn.metrics import precision_score, recall_score
ni = err[err.source == "newsintel"]
newsintel_slice = None
if len(ni):
    newsintel_slice = {
        "n": int(len(ni)),
        "precision": round(float(precision_score(ni.gold, ni.pred, zero_division=0)), 3),
        "recall": round(float(recall_score(ni.gold, ni.pred, zero_division=0)), 3),
        "f1": round(float(f1_score(ni.gold, ni.pred, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(ni.gold, ni.prob)), 3) if ni.gold.nunique() > 1 else None,
        "ranking": ranking_by_source.get("newsintel"),
        "bn_f1": round(float(f1_score(ni[ni.language == "bn"].gold, ni[ni.language == "bn"].pred,
                                      zero_division=0)), 3) if (ni.language == "bn").any() else None,
    }
    print("\n=== NewsIntel-only slice (Bengali public-safety — the target domain) ===")
    print(f"  classification: P {newsintel_slice['precision']}  R {newsintel_slice['recall']}  "
          f"F1 {newsintel_slice['f1']}  ROC-AUC {newsintel_slice['roc_auc']}  (n={newsintel_slice['n']:,})")
    print(f"  bn-only F1: {newsintel_slice['bn_f1']}")
    print(f"  ranking: {newsintel_slice['ranking']}")

metrics = {"classification": {"roc_auc": float(roc), "pr_auc": float(pr),
           "f1": float(f1_score(y_true, y_pred, zero_division=0))},
           "ranking": ranking, "ranking_by_source": ranking_by_source,
           "ranking_by_target_type": ranking_by_target,
           "newsintel_slice": newsintel_slice, "config": CFG}
json.dump(metrics, open(REPORTS / "evidence_metrics.json", "w"), indent=2, default=str)

# %% [markdown]
# ## Save + `select_evidence()` inference API

# %%
trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
print("saved →", MODEL_DIR)

import re, unicodedata

_SENT = re.compile(r"(?<=[।.!?])\s+")
def _split(text):
    return [s.strip() for s in _SENT.split(unicodedata.normalize("NFC", text)) if len(s.strip()) >= 3]

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

def _score_pairs(conds, sents, batch=64):
    scores = np.zeros(len(sents), dtype="float32")
    for s in range(0, len(sents), batch):
        enc = tokenizer(conds[s:s + batch], sents[s:s + batch], return_tensors="pt",
                        truncation=True, max_length=CFG["max_length"], padding=True).to(device)
        with torch.no_grad():
            scores[s:s + batch] = torch.softmax(model(**enc).logits, -1)[:, 1].cpu().numpy()
    return scores

def select_evidence(document, target, target_type, event_type=None, target_description="",
                    top_k=5):
    """Rank a document's sentences for a target; return the top-k with scores.

    `document` may be raw text or a pre-split list of sentences. Works for any
    target_type (EVENT / ATTRIBUTE / RELATION / CLAIM / QUESTION / free text).
    """
    sents = document if isinstance(document, list) else _split(document)
    if not sents:
        return []
    cond = (f"type: {target_type} | target: {target} | need: {target_description} | "
            f"event: {event_type or ''}")
    scores = _score_pairs([cond] * len(sents), sents)
    ranked = sorted(zip(sents, scores), key=lambda x: -x[1])[:top_k]
    return [{"sentence": s, "score": round(float(sc), 4)} for s, sc in ranked]

print(select_evidence(
    "সাভারে বাস ও ট্রাকের সংঘর্ষে ৩ জন নিহত হয়েছেন। পুলিশ ঘটনাস্থল পরিদর্শন করেছে।",
    target="death_count", target_type="ATTRIBUTE",
    target_description="number of people killed", top_k=2))

# %% [markdown]
# ## Optional — ONNX + INT8 export (CPU deployment)

# %%
if CFG["export_onnx"]:
    try:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "optimum[onnxruntime]"], check=False)
        from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        onnx_dir = MODEL_DIR.parent / "evidence_onnx"
        ORTModelForSequenceClassification.from_pretrained(str(MODEL_DIR), export=True).save_pretrained(str(onnx_dir))
        tokenizer.save_pretrained(str(onnx_dir))
        q = ORTQuantizer.from_pretrained(str(onnx_dir))
        q.quantize(save_dir=str(onnx_dir / "int8"),
                   quantization_config=AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False))
        tokenizer.save_pretrained(str(onnx_dir / "int8"))
        print("ONNX + INT8 →", onnx_dir)
    except Exception as exc:
        print(f"ONNX export skipped ({exc})")

# %% [markdown]
# ## FastAPI `/evidence` endpoint (written to the export package)
#
# Batched, CPU/GPU, dynamic-batching friendly. Prefers INT8 ONNX when present.

# %%
API = '''"""Generic target-conditioned evidence selector — inference API."""
import re, unicodedata
from pathlib import Path
from typing import List, Optional, Union

from fastapi import FastAPI
from pydantic import BaseModel

MODEL_ROOT = Path(__file__).parent / "models"
INT8, PT = MODEL_ROOT / "evidence_onnx_int8", MODEL_ROOT / "evidence"
MAX_LEN = 192
app = FastAPI(title="Generic Evidence Selector", version="1.0")


def _load():
    from transformers import AutoTokenizer
    if INT8.exists():
        from optimum.onnxruntime import ORTModelForSequenceClassification
        return (ORTModelForSequenceClassification.from_pretrained(str(INT8)),
                AutoTokenizer.from_pretrained(str(INT8)), "int8")
    import torch  # noqa
    from transformers import AutoModelForSequenceClassification
    return (AutoModelForSequenceClassification.from_pretrained(str(PT)).eval(),
            AutoTokenizer.from_pretrained(str(PT)), "pytorch")


model, tokenizer, backend = _load()
_SENT = re.compile(r"(?<=[\\u0964.!?])\\s+")


def _split(t):
    return [s.strip() for s in _SENT.split(unicodedata.normalize("NFC", t)) if len(s.strip()) >= 3]


def _scores(conds, sents, batch=64):
    import numpy as np, torch
    out = np.zeros(len(sents), dtype="float32")
    for s in range(0, len(sents), batch):
        enc = tokenizer(conds[s:s + batch], sents[s:s + batch], return_tensors="pt",
                        truncation=True, max_length=MAX_LEN, padding=True)
        with torch.no_grad():
            logits = model(**enc).logits
        out[s:s + batch] = torch.softmax(torch.as_tensor(logits), -1)[:, 1].numpy()
    return out


class EvidenceIn(BaseModel):
    document: Union[str, List[str]]
    target: str
    target_type: str = "ATTRIBUTE"
    target_description: str = ""
    event_type: Optional[str] = None
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok", "backend": backend}


@app.post("/evidence")
def evidence(inp: EvidenceIn):
    sents = inp.document if isinstance(inp.document, list) else _split(inp.document)
    if not sents:
        return {"evidence": []}
    cond = (f"type: {inp.target_type} | target: {inp.target} | "
            f"need: {inp.target_description} | event: {inp.event_type or ''}")
    sc = _scores([cond] * len(sents), sents)
    order = sc.argsort()[::-1][:inp.top_k]
    return {"evidence": [{"sentence": sents[i], "score": round(float(sc[i]), 4)} for i in order]}
'''
pkg = ARTIFACTS / "evidence_api"
(pkg / "models").mkdir(parents=True, exist_ok=True)
(pkg / "inference_evidence_api.py").write_text(API)
print("FastAPI written →", pkg / "inference_evidence_api.py")

# %% [markdown]
# ## Where this fits in the pipeline
#
# ```
# Document → Relevance Classifier → Event Classifier → Event-Type Classifier
#          → Sentence-Evidence Selector (this)  ← narrows sentences per target
#          → NER → Relation Extraction → Knowledge Graph → JSON Extraction
#          → Vector Store + SQL + Graph  → RAG / Analytics / Copilot
# ```
# The evidence selector runs *before* NER/RE: given a target (event type or a
# specific attribute), it retrieves the handful of sentences worth parsing —
# cutting downstream cost and boosting precision, in any document domain.

# %%
print("done — classification F1", round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
      "| ranking", ranking)
