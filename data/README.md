# Data

This directory holds **documentation, schemas, and synthetic samples only**.

No corpus, no LLM call log, no pipeline state, and no model artifact is tracked
in git. `.gitignore` excludes everything under `data/` except the four paths
listed below.

```
data/
├── README.md      ← you are here
├── schemas/       JSON Schema for every artifact the pipeline produces
└── samples/       synthetic examples — never real article text
```

Governance, licensing, personal-information handling, bias, and reproduction
instructions: [`docs/datasets/data-governance.md`](../docs/datasets/data-governance.md).

## What lives here at run time (git-ignored)

| Path | Contents |
|---|---|
| `data/kaggle/` | The downloaded source corpus |
| `data/staging/` | Pipeline parquets, stage by stage |
| `data/llm_calls/` | `llm_calls.jsonl` — every LLM teacher call, and the response cache it powers |
| `data/generic/` | Datasets built for the five distilled models |
| `data/events/` | Optional JSON drop-zone |

These are user-generated state. Some of them took hours of LLM calls to produce.
They are not recoverable from the repository.

## Schemas

Generated from the Pydantic models that define them, so they cannot drift from
the code:

| File | Source |
|---|---|
| `canonical_article.schema.json` | `newsintel_staging.schemas.article.CanonicalArticle` |
| `pass1_output.schema.json` | `newsintel_staging.schemas.pass1.Pass1Output` |
| `promotion_record.schema.json` | `newsintel_staging.schemas.promotion.PromotionRecord` |
| `event_detection_output.schema.json` | `ml.models.event_detection.schema.RelevanceOutput` |
| `event_classification_output.schema.json` | `ml.models.event_classification.schema.EventTypeOutput` |
| `evidence_selection_output.schema.json` | `ml.models.evidence_selection.schema.EvidenceOutput` |
| `ner_output.schema.json` | `ml.models.named_entity_recognition.schema.NEROutput` |
| `relation_extraction_output.schema.json` | `ml.models.relation_extraction.schema.RelationOutput` |

## Samples

Every file in `samples/` is **synthetic**. The people, places, and incidents in
them are invented. Real article text is the publishers' copyright and is never
committed here.

- `articles.sample.jsonl` — three ingestion-shaped articles (English accident,
  Bengali flood/crop, and an irrelevant business story the detector should
  drop). All three validate against `CanonicalArticle`.
- `pipeline_output.sample.json` — one document traversing all five stages, with
  the output of each. The scores are illustrative, hand-written values, **not**
  the output of a real model run; do not cite them as metrics.

## The corpus, in numbers

| | |
|---|---|
| Raw rows | 13,674 |
| After cleaning and deduplication | 9,916 (−24%) |
| After prefiltering | 1,741 |
| Positive rate from the LLM teacher | ~6% |

Deduplication runs **before** the train/validation/test split. Bangladeshi
outlets republish wire copy with minor edits, so near-duplicates on both sides
of a split would inflate every reported metric.
