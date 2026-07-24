# Relation Extractor

**Registry key** `re` · **Hugging Face** [`saidylive/newsintel-re`](https://huggingface.co/saidylive/newsintel-re) · **Stage 5 of 5**

## Purpose

Turns a bag of entities into a structured record by classifying the relation
between each candidate pair. This is the step that converts "there is a number
and there is a place in this sentence" into "**three deaths** occurred **in
Cox's Bazar**".

## Position in the pipeline

```
NER → [ RELATION EXTRACTOR ] → knowledge graph → search / analytics / RAG
              │
              └─ typed triples (head, relation, tail)
```

## Input schema

`ml/models/relation_extraction/schema.py::RelationInput`

| Field | Type | Notes |
|---|---|---|
| `doc_id` | `str` | Stable article identifier |
| `sentence` | `str` | Sentence with `[E1]…[/E1]` and `[E2]…[/E2]` markers applied |
| `head`, `tail` | `str` | Entity surface forms |
| `head_type`, `tail_type` | `str \| None` | Types from the NER stage |

The model reads entity positions from the inline markers. **Passing an unmarked
sentence returns a confident `NO_RELATION`** — a silent failure worth asserting
against in the caller.

## Output schema

`RelationOutput` containing `Triple` items (`head`, `relation`, `tail`,
`score`). `NO_RELATION` pairs are dropped before the list is built.

## Base model

`xlm-roberta-base`, sequence classification over the marked sentence.

## Supported languages

Bengali (`bn`), English (`en`). Re-DocRED and SemEval-2010 Task 8 supplement
the domain silver labels with general relational structure.

## Label taxonomy

**19 labels**, including the negative class:

| | | |
|---|---|---|
| `NO_RELATION` | `OCCURRED_IN` | `OCCURRED_ON` |
| `INVOLVES_PERSON` | `INVOLVES_ORG` | `INVOLVES_VEHICLE` |
| `HAS_DEATH_COUNT` | `HAS_INJURY_COUNT` | `HAS_DAMAGE_COUNT` |
| `HAS_AFFECTED_COUNT` | `HAS_CROP` | `HAS_PRODUCTION_AMOUNT` |
| `HAS_CRIME_TYPE` | `HAS_DISASTER_TYPE` | `ARRESTED_BY` |
| `REPORTED_BY` | `LOCATED_IN` | `PART_OF` |
| `ALIAS_OF` | | |

Authoritative list: `RELATIONS` in
[`ml/preprocessing/prepare_re_dataset.py`](../../preprocessing/prepare_re_dataset.py).

## Training entry point

```bash
make train MODEL=relation_extraction
```

Source: [`ml/training/train_relation_extractor.py`](../../training/train_relation_extractor.py)
Dataset construction: [`ml/preprocessing/prepare_re_dataset.py`](../../preprocessing/prepare_re_dataset.py)

Negatives are sampled from co-occurring entity pairs in the same sentence at
1 positive : 2 `NO_RELATION`. As with NER, the committed default is 2 epochs —
a Colab smoke run, not a production schedule.

## Evaluation entry point

```bash
make evaluate MODEL=relation_extraction
```

Writes `reports/generic/re_test_metrics.json`. Report macro-F1 **excluding**
`NO_RELATION`; including it inflates the headline number, because the negative
class is two-thirds of the data and trivially easy.

## Configuration

[`ml/configs/relation_extraction.yaml`](../../configs/relation_extraction.yaml)

## Inference example

```python
from newsintel_serving import load_model

re_model = load_model("re")
out = re_model.predict(
    sentence="[E1]Three[/E1] people died in [E2]Cox's Bazar[/E2].",
    head="Three", tail="Cox's Bazar",
    head_type="NUMBER", tail_type="LOCATION",
)
print(out["triples"])   # [{'head': 'Three', 'relation': 'HAS_DEATH_COUNT', ...}]
```

## Hugging Face repository

[`saidylive/newsintel-re`](https://huggingface.co/saidylive/newsintel-re)

## Metrics

On the silver test set:

| Metric | Value |
|---|---:|
| macro-F1 | **0.782** |
| accuracy | 0.939 |

Macro-F1 here **includes** `NO_RELATION` (itself F1 0.95 over 7,148 of 12,373
test pairs). Strongest relations: `INVOLVES_VEHICLE` 0.997, `OCCURRED_IN` 0.99,
`HAS_CRIME_TYPE` 0.996. Weakest have almost no support — `HAS_CROP` (2 examples)
and `HAS_PRODUCTION_AMOUNT` (1) both score 0. Full per-relation table in
[docs/models/evaluation-status.md](../../../docs/models/evaluation-status.md).

Silver labels. Source: `reports/generic/re_test_metrics.json` +
`re_per_relation_metrics.csv`. A **superseded** 16-label local model scored 0.452
macro-F1 — a different taxonomy, not comparable. The published manifest still
reads `"metrics": {}`; re-publish to embed these.

## Limitations

- **Sentence-local only.** A relation whose arguments sit in different
  sentences is unreachable — cross-sentence and document-level relations are
  simply not modelled.
- **No coreference resolution**, which compounds the previous limitation.
- **Quadratic candidate generation.** An entity-dense sentence produces many
  pairs; the caller is responsible for capping them.
- **Rare relations are weak.** Labels with little support in the silver data
  will have poor recall regardless of the macro-F1 headline.
- **Marker dependence.** Output is meaningless without correct `[E1]`/`[E2]`
  marking, and it fails silently rather than raising.
