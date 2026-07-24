# Multilingual NER

**Registry key** `ner` · **Hugging Face** [`saidylive/newsintel-ner`](https://huggingface.co/saidylive/newsintel-ner) · **Stage 4 of 5**

## Purpose

Extracts the entities a public-safety event record is built from: who, where,
what vehicle, how many, which crop, what kind of disaster or crime. These become
the nodes of the knowledge graph and the arguments the relation extractor links.

## Position in the pipeline

```
evidence selection → [ NER ] → relation extraction → knowledge graph
                        │
                        └─ entities = graph nodes, and RE candidate arguments
```

## Input schema

`ml/models/named_entity_recognition/schema.py::NERInput`

| Field | Type | Notes |
|---|---|---|
| `doc_id` | `str` | Stable article identifier |
| `text` | `str` | Raw text; tokenization and word–subword alignment are internal |

## Output schema

`NEROutput` containing `Entity` items:

| Field | Type | Notes |
|---|---|---|
| `type` | `str` | One of the 11 entity types |
| `text` | `str` | Surface form |
| `start`, `end` | `int` | **Character** offsets into the input text |
| `score` | `float` | Mean subword probability across the span |

Bengali is not byte-aligned to Latin script — consumers must index with
character offsets, never byte offsets.

## Base model

`xlm-roberta-base`, token classification with `aggregation_strategy="first"`
(the first subword of a word carries the label; continuations are masked to
`-100` in the loss).

## Supported languages

Bengali (`bn`), English (`en`). Public multilingual corpora (WikiANN bn+en,
MultiCoNER) are mixed with the domain silver labels so the model keeps general
entity competence while learning the public-safety vocabulary.

## Label taxonomy

**11 entity types → 23 BIO tags** (`O` plus `B-`/`I-` per type):

| | | |
|---|---|---|
| `PERSON` | `ORG` | `LOCATION` |
| `DATE` | `NUMBER` | `QUANTITY` |
| `VEHICLE` | `CROP` | `DISASTER_TYPE` |
| `CRIME_TYPE` | `FACILITY` | |

Authoritative list: `ENTITY_TYPES` in
[`ml/preprocessing/prepare_ner_dataset.py`](../../preprocessing/prepare_ner_dataset.py).
The publisher reads the real labels back from the trained model's
`config.json` `id2label`, so a drift between code and weights cannot ship
silently.

> Not to be confused with the **13-type** schema in
> `newsintel_staging/kg/ner_schema.py`. That is the LLM-teacher taxonomy used to
> generate silver labels; the distilled model was never trained on it.

## Training entry point

```bash
make train MODEL=named_entity_recognition
```

Source: [`ml/training/train_ner.py`](../../training/train_ner.py)
Dataset construction: [`ml/preprocessing/prepare_ner_dataset.py`](../../preprocessing/prepare_ner_dataset.py)

The committed default is 2 epochs — a Colab-friendly smoke run. Raise to 5–8
in the config for a real training run.

## Evaluation entry point

```bash
make evaluate MODEL=named_entity_recognition
```

Writes `reports/generic/ner_test_metrics.json`. Scored with `seqeval` at the
entity level (exact span + type match), overall and per label.

## Configuration

[`ml/configs/named_entity_recognition.yaml`](../../configs/named_entity_recognition.yaml)

## Inference example

```python
from newsintel_serving import load_model

ner = load_model("ner")
for entity in ner.predict("A truck overturned in Cox's Bazar, killing two.")["entities"]:
    print(entity["type"], entity["text"], entity["start"], entity["end"])
```

## Hugging Face repository

[`saidylive/newsintel-ner`](https://huggingface.co/saidylive/newsintel-ner)

## Metrics

On the silver test set, entity-level (exact span + type):

| Metric | Value |
|---|---:|
| entity-F1 | **0.841** |
| precision | 0.826 |
| recall | 0.856 |
| token accuracy | 0.944 |

Strongest types: `DISASTER_TYPE` 0.97, `VEHICLE` 0.93, `CROP` 0.94,
`CRIME_TYPE` 0.92. Weakest: `DATE` 0.55, `NUMBER` 0.74, and `QUANTITY` (support 1,
not meaningful). Full per-label table in
[docs/models/evaluation-status.md](../../../docs/models/evaluation-status.md).

Silver labels. Source: `reports/generic/ner_test_metrics.json` +
`ner_per_label_metrics.csv`. A **superseded** 13-type local model scored 0.507
span-F1 — a different taxonomy, not comparable. The published manifest still
reads `"metrics": {}`; re-publish to embed these.

## Limitations

- **Bengali underperforms English** on rare types. The silver labels are
  weaker in Bengali, and the public corpora are English-heavy.
- **`NUMBER` vs `QUANTITY` is a fuzzy boundary** and a known confusion pair;
  downstream numeric normalisation should not assume the split is clean.
- **`LOCATION` is not resolved.** Linking a surface form to a district or
  coordinate is a separate step — the GeoNames gazetteer in
  `newsintel_staging/geo/`, not this model.
- **256-token window**; long articles are processed in evidence-selected
  chunks rather than whole.
- **No coreference.** "the driver" and a named person are separate entities
  with no link between them.
