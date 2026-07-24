# Event Detector

**Registry key** `relevance` · **Hugging Face** [`saidylive/newsintel-relevance`](https://huggingface.co/saidylive/newsintel-relevance) · **Stage 1 of 5**

## Purpose

A binary gate: *does this document report a real-world public-safety event?*
Most news is opinion, politics, sport, or business. This model drops that
majority in one cheap pass so the four heavier stages downstream only ever see
plausible candidates.

## Position in the pipeline

```
ingestion → cleaning/dedup → [ EVENT DETECTOR ] → event classification
                                    │
                                    └─ not_relevant → dropped, not stored
```

Everything downstream is conditioned on this decision, which is why the model
is tuned for **recall, not accuracy**. A document dropped here can never be
recovered by a later stage, so precision is maximised only subject to holding
recall at the configured floor (`recall_floor: 0.97`).

## Input schema

`ml/models/event_detection/schema.py::RelevanceInput`

| Field | Type | Notes |
|---|---|---|
| `doc_id` | `str` | Stable article identifier |
| `text` | `str` | Title + lead, or the full body |

Truncated at 256 tokens. Passing the full body costs time without adding
recall — the relevance signal is in the headline and lead.

## Output schema

`RelevanceOutput`

| Field | Type | Notes |
|---|---|---|
| `score` | `float` | P(relevant) |
| `relevant` | `bool` | `score >= threshold` — **not** an argmax |
| `threshold` | `float` | The tuned value actually applied |

## Base model

`xlm-roberta-base`, fine-tuned for sequence classification.

## Supported languages

Bengali (`bn`) and English (`en`). XLM-R's shared subword vocabulary is what
makes one model cover both without a language-detection step.

## Label taxonomy

`not_relevant`, `relevant`

Silver labels come from the LLM teacher pass — `no_event` in
`03_pass1_results.parquet`, inverted (`relevant = NOT no_event`). The LLM is
used only to build the training set; it is never called at inference time.

## Training entry point

```bash
make train MODEL=event_detection
# or
python -m ml.training --model event_detection --config ml/configs/event_detection.yaml
```

Source: [`ml/training/train_event_detector.py`](../../training/train_event_detector.py)

## Evaluation entry point

```bash
make evaluate MODEL=event_detection
```

Writes `reports/generic/relevance_metrics.json`, which the publisher embeds in
the Hugging Face model card.

## Configuration

[`ml/configs/event_detection.yaml`](../../configs/event_detection.yaml).
Override any key with `NEWSINTEL_EVENT_DETECTION_<KEY>` — see
[`ml/common/config.py`](../../common/config.py).

## Inference example

```python
from newsintel_serving import load_model

detector = load_model("relevance")          # downloads the published bundle
result = detector.predict("তিনজন নিহত হয়েছেন সড়ক দুর্ঘটনায়")
print(result["relevant"], result["score"])
```

The threshold ships inside the bundle, so serving applies the same cut-off the
evaluation reported. See [`newsintel_serving/README.md`](../../../newsintel_serving/README.md).

## Metrics

On the silver test set, at the tuned threshold `0.0982` (chosen to hold recall
at the 0.97 floor):

| Metric | Value |
|---|---:|
| F1 | **0.917** |
| Precision | 0.875 |
| Recall | 0.963 |
| ROC-AUC | 0.957 |
| PR-AUC | 0.978 |

Silver labels — this measures agreement with the LLM teacher, not gold ground
truth. Source: `reports/generic/relevance_metrics.json`. The published bundle
manifest still reads `"metrics": {}`; re-publish to embed these. Full context in
[docs/models/evaluation-status.md](../../../docs/models/evaluation-status.md).

## Limitations

- **Recall-first by design.** Expect false positives; the event classifier and
  evidence selector are the second and third filters, not this one.
- **Trained on silver labels.** Ceiling is bounded by the LLM teacher's own
  accuracy on Bengali, which was measurably worse than on English.
- **Bangladeshi domain.** Trained on Bangladeshi news; "public-safety event"
  reflects that editorial context and reporting style. Transfer to other
  regions or to non-news text is unvalidated.
- **256-token window.** An event mentioned only deep in a long article can be
  missed entirely.
