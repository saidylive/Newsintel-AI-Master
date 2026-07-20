"""Model-card generation — a Hugging Face README.md built from the manifest.

The manifest already carries everything a card needs (task, labels, thresholds,
decision rule, version). This renders it as a proper HF model card with YAML
frontmatter, plus real metrics when the notebook's ``reports/generic`` JSON is
available. Metrics are NEVER invented: if the report is missing the card says so.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_LICENSE = "cc-by-nc-4.0"

_PIPELINE_TAG = {
    "ner": "token-classification",
    "re": "text-classification",
    "relevance": "text-classification",
    "event_type": "text-classification",
    "evidence": "text-classification",
}

# Which metric keys to surface per task, in order, with display names.
_HEADLINE = {
    "relevance": [("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"),
                  ("precision", "Precision"), ("recall", "Recall"), ("threshold", "Threshold")],
    "event_type": [("macro_f1", "macro-F1"), ("accuracy", "Accuracy"), ("weighted_f1", "weighted-F1")],
    "ner": [("overall_f1", "seqeval F1"), ("overall_precision", "Precision"),
            ("overall_recall", "Recall"), ("f1", "F1")],
    "re": [("accuracy", "Accuracy"), ("macro_f1", "macro-F1"), ("weighted_f1", "weighted-F1")],
    "evidence": [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("f1", "F1")],
}


def load_metrics(reports_dir, spec) -> dict | None:
    """Read the notebook-written metrics JSON for this model, if present."""
    if not (reports_dir and spec.metrics_file):
        return None
    p = Path(reports_dir) / spec.metrics_file
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _flatten(d, prefix="", out=None):
    """Metrics JSONs nest (e.g. evidence: {'classification': {...}}) — flatten one level."""
    out = {} if out is None else out
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            _flatten(v, f"{prefix}{k}.", out)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = v
            out.setdefault(k, v)          # also expose the bare key
    return out


def _metrics_table(task: str, metrics: dict | None) -> str:
    if not metrics:
        return ("_No metrics report was available when this card was generated._\n\n"
                "Run the training notebook to write `reports/generic/…_metrics.json`, "
                "then re-publish.\n")
    flat = _flatten(metrics)
    rows = []
    for key, label in _HEADLINE.get(task, []):
        if key in flat:
            rows.append(f"| {label} | {flat[key]:.4g} |")
    if not rows:                          # unknown shape — show what we have
        rows = [f"| {k} | {v:.4g} |" for k, v in list(flat.items())[:8]]
    return "| Metric | Value |\n|---|---|\n" + "\n".join(rows) + "\n"


def _usage_snippet(manifest: dict, repo_id: str) -> str:
    task = manifest["task"]
    if task == "ner":
        return f'''```python
# Torch-free: INT8 ONNX + the fast tokenizer's offset mapping.
from huggingface_hub import snapshot_download
import onnxruntime as ort, numpy as np
from transformers import AutoTokenizer

d = snapshot_download("{repo_id}", revision="{manifest['version']}",
                      allow_patterns=["model_int8.onnx", "*.json", "*.model"])
tok = AutoTokenizer.from_pretrained(d, use_fast=True)
sess = ort.InferenceSession(f"{{d}}/model_int8.onnx", providers=["CPUExecutionProvider"])

enc = tok("সাভারে বাস-ট্রাকের সংঘর্ষে নিহত ২", return_offsets_mapping=True)
logits = sess.run(None, {{"input_ids": np.array([enc["input_ids"]], dtype=np.int64),
                         "attention_mask": np.array([enc["attention_mask"]], dtype=np.int64)}})[0][0]
# Aggregate sub-tokens into WORDS, each taking its FIRST sub-token's label
# (HF aggregation_strategy="first") — otherwise Bengali spans get truncated.
```

Or use the maintained implementation, which handles aggregation for you:

```python
from newsintel_serving import ServingPipeline   # pip install onnxruntime
```'''
    pair = task == "evidence"
    example = ('tok("type: ATTRIBUTE | target: death_count | need:  | event: accident",\n'
               '            "সাভারে সংঘর্ষে ৩ জন নিহত হয়েছেন।", return_tensors="np")'
               if pair else 'tok("সাভারে বাস-ট্রাকের সংঘর্ষে নিহত ২", return_tensors="np")')
    decide = manifest["output"]["apply"]
    return f'''```python
from huggingface_hub import snapshot_download
import onnxruntime as ort, numpy as np
from transformers import AutoTokenizer

d = snapshot_download("{repo_id}", revision="{manifest['version']}",
                      allow_patterns=["model_int8.onnx", "*.json", "*.model"])
tok = AutoTokenizer.from_pretrained(d)
sess = ort.InferenceSession(f"{{d}}/model_int8.onnx", providers=["CPUExecutionProvider"])

enc = {example}
logits = sess.run(None, {{k: v for k, v in enc.items()
                         if k in {{i.name for i in sess.get_inputs()}}}})[0]
# decision rule (from model_manifest.json):
#   {decide}
```'''


def build_card(manifest: dict, *, repo_id: str, metrics: dict | None = None,
               license_id: str = DEFAULT_LICENSE, spec=None) -> str:
    """Render a complete HF model card for one published bundle."""
    task = manifest["task"]
    labels = manifest.get("labels") or []
    thresholds = manifest.get("thresholds")
    summary = getattr(spec, "summary", "") or manifest.get("stage", "")

    label_block = ("\n".join(f"- `{l}`" for l in labels) if len(labels) <= 25
                   else f"{len(labels)} labels — see `model_manifest.json`.")
    thr_block = ("\n".join(f"- `{k}`: {v}" for k, v in thresholds.items())
                 if thresholds else "_None — this model emits raw scores; the caller ranks or thresholds._")

    return f"""---
license: {license_id}
language:
- bn
- en
base_model: {manifest.get('base_model', 'xlm-roberta-base')}
pipeline_tag: {_PIPELINE_TAG.get(task, 'text-classification')}
library_name: onnxruntime
tags:
- bengali
- bangla
- information-extraction
- event-extraction
- onnx
- int8
- quantized
- news
---

# {repo_id.split('/')[-1]}

{summary}

Part of **NewsIntel AI** — a CPU-deployable, LLM-free pipeline that extracts structured
public-safety events (accidents, disasters, crimes) from Bangladeshi news in **Bengali and
English**. This model is stage **{manifest.get('stage', '—')}** of that chain:

```
document → relevance gate → event-type router → evidence selection
         → NER → relation extraction → knowledge graph → structured event JSON
```

## Model details

| | |
|---|---|
| Base model | `{manifest.get('base_model', 'xlm-roberta-base')}` |
| Task | `{task}` |
| Input | `{manifest['input']['kind']}` |
| Max length | {manifest['max_length']} |
| Format | ONNX INT8 (dynamic quantization), ~279 MB |
| Version | `{manifest['version']}` |
| Languages | Bengali (primary, ~96% of training corpus), English |

### Labels
{label_block}

### Thresholds
{thr_block}

### Decision rule
```
{manifest['output']['apply']}
```
These values also ship machine-readable in `model_manifest.json`, so a serving process can
consume the model without hardcoding anything.

## Evaluation

{_metrics_table(task, metrics)}

## Usage

{_usage_snippet(manifest, repo_id)}

## Training data & provenance

Trained on the **`bd_eng_news_daily`** Kaggle corpus of Bangladeshi news (~713k articles,
~96% Bengali by character ratio). Labels are **silver, not human-annotated**: a teacher LLM
produced structured event annotations, which were distilled into these small models. No
manual annotation was performed at any stage.

This matters for how you read the metrics: they measure **agreement with LLM-generated
labels**, not with human ground truth. There is no human-labelled evaluation set.

## Limitations & bias

- **Silver labels cap the ceiling.** Systematic teacher-LLM errors are inherited.
- **Domain-specific.** Tuned to Bangladeshi public-safety news; expect degradation on other
  domains, regions, or registers.
- **Opinion pieces leak through.** Editorials and foreign wire stories are sometimes
  classified as events by the upstream gate/router.
- **Entity noise.** NER tags some generic Bengali nouns (e.g. রাজধানীর "of the capital",
  সদর "HQ") as locations.
- **No calibration.** Confidence-style outputs are uncalibrated; do not read them as
  probabilities of correctness.
- **INT8 quantization** trades a little accuracy for ~4× size reduction and CPU speed.
- **Not for high-stakes use.** Casualty counts and event classifications are unverified
  model output and must not be used for emergency response, journalism, or policy without
  human review.

## License

Released under **{license_id}** — free to share and adapt **for non-commercial purposes**
with attribution. Note that the training corpus consists of copyrighted news articles and
the labels were LLM-distilled; downstream users are responsible for their own compliance.

## Citation

```bibtex
@software{{newsintel_ai,
  title  = {{NewsIntel AI: distilled multilingual event extraction for Bangladeshi news}},
  author = {{Md. Sheikh Saidy}},
  year   = {{2026}},
  url    = {{https://huggingface.co/{repo_id}}}
}}
```
"""
