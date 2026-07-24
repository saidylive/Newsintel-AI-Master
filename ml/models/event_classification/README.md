# Event Classifier

**Registry key** `event_type` · **Hugging Face** [`saidylive/newsintel-event-type`](https://huggingface.co/saidylive/newsintel-event-type) · **Stage 2 of 5**

## Purpose

Routes a relevant document to the event types it reports. **Multi-label, not
multi-class** — a bus swept off a flooded road is both an accident and a
disaster, and forcing a single winner would lose half the record.

## Position in the pipeline

```
event detection → [ EVENT CLASSIFIER ] → evidence selection → NER → RE
                          │
                          └─ fired labels condition every later stage
```

The fired labels select which extraction targets the evidence selector is asked
about, so a missed label silently truncates the final event record.

## Input schema

`ml/models/event_classification/schema.py::EventTypeInput`

| Field | Type | Notes |
|---|---|---|
| `doc_id` | `str` | Stable article identifier |
| `text` | `str` | Title + lead, or the full body |

## Output schema

`EventTypeOutput`

| Field | Type | Notes |
|---|---|---|
| `scores` | `dict[str, float]` | Per-label sigmoid probability |
| `fired` | `list[str]` | Labels that cleared **their own** threshold |
| `thresholds` | `dict[str, float]` | Per-label cut-offs from the bundle |

`fired` can legitimately be empty: the gate accepted the document, but no type
was confident. That is a real outcome, not an error state.

## Base model

`xlm-roberta-base` with a sigmoid multi-label head.

## Supported languages

Bengali (`bn`), English (`en`).

## Label taxonomy

`accident`, `disaster`, `crime`

Class balance is uneven — `disaster` is the rarest. Training caps the BCE
positive-class up-weight (`pos_weight_cap: 10.0`) so the rare label cannot
dominate the loss and flood the router with false positives.

## Training entry point

```bash
make train MODEL=event_classification
```

Source: [`ml/training/train_event_classifier.py`](../../training/train_event_classifier.py)

## Evaluation entry point

```bash
make evaluate MODEL=event_classification
```

Writes `reports/generic/event_type_metrics.json`. Report **per-label** P/R/F1
and macro-F1; a single accuracy number hides the rare-class behaviour that
matters here.

## Configuration

[`ml/configs/event_classification.yaml`](../../configs/event_classification.yaml)

## Inference example

```python
from newsintel_serving import load_model

classifier = load_model("event_type")
out = classifier.predict("Flash flood sweeps bus off highway; three dead")
print(out["fired"])     # e.g. ['accident', 'disaster']
print(out["scores"])
```

## Hugging Face repository

[`saidylive/newsintel-event-type`](https://huggingface.co/saidylive/newsintel-event-type)

## Metrics

On the silver test set, at the tuned per-label thresholds (`accident 0.675`,
`disaster 0.75`, `crime 0.55`):

| Metric | Value |
|---|---:|
| macro-F1 | **0.884** |
| micro-F1 | 0.897 |
| is-event (any label fired) F1 | 0.930 |

Silver labels. Source: `reports/generic/event_type_metrics.json`. The published
bundle manifest still reads `"metrics": {}`; re-publish to embed these. See
[docs/models/evaluation-status.md](../../../docs/models/evaluation-status.md).

## Limitations

- **Three coarse types.** `crop_report`, which the LLM staging pipeline models
  as a separate category, has no label here. Crop and agricultural-loss
  reporting is not routed by this model.
- **Per-label thresholds are tuned on the validation split** and will drift if
  the incoming distribution shifts (season, election cycle, monsoon).
- **Overlapping types are learned from silver labels**, so co-occurrence
  patterns inherit the teacher's biases.
- **256-token window**, same truncation caveat as the detector.
