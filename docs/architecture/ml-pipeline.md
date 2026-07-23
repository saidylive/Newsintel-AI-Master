# ML pipeline

How the five models compose, why they are separate models, and how a document
moves through them.

## The funnel

```mermaid
flowchart TD
    A["Article<br/>Bengali or English"] --> B["Clean + deduplicate"]
    B --> C["Prefilter<br/>keyword + embedding union"]
    C --> D{"1 · Event Detector<br/>relevant?"}
    D -->|no| X["Dropped"]
    D -->|yes| E["2 · Event Classifier<br/>accident / disaster / crime"]
    E --> F["3 · Evidence Selector<br/>top-k sentences per target"]
    F --> G["4 · Multilingual NER<br/>11 entity types"]
    G --> H["5 · Relation Extractor<br/>19 relations"]
    H --> I["Knowledge graph<br/>entity linking + triples"]
    I --> J["Structured event record<br/>+ cited evidence"]
    J --> K["Search · analytics · RAG"]
```

Each stage narrows the input for the next. The prefilter and the detector do
the volume reduction cheaply; the three heavier models only ever run on
documents that survived.

## Why five models and not one

A single end-to-end model would be simpler to ship and worse in every way that
matters here:

- **Different granularities.** Relevance and event type are document-level;
  evidence is sentence-level; NER is token-level; RE is pair-level. One head
  cannot serve all four without compromise.
- **Independent thresholds.** The gate is tuned for recall, the classifier for
  per-label balance, the selector for ranking. These are genuinely different
  operating points.
- **Independent iteration.** Retraining NER does not invalidate the classifier.
  Each model versions and releases on its own schedule.
- **Cost.** Cheap stages reject most documents before an expensive stage runs.
- **Auditability.** A wrong output can be attributed to a specific stage.

The cost is integration complexity, which is exactly what
`ml/common/registry.py` exists to contain.

## The teacher–student split

```mermaid
sequenceDiagram
    participant C as Corpus
    participant L as LLM teacher<br/>(newsintel_staging)
    participant S as Silver labels<br/>(parquet)
    participant T as Training<br/>(ml/training)
    participant H as Hugging Face
    participant P as Production<br/>(newsintel_serving)

    C->>L: Pass 1 — classify
    L->>S: no_event / has_accident / ...
    C->>L: Pass 2 — structured extraction
    L->>S: events, spans, counts
    S->>T: build datasets (ml/preprocessing)
    T->>T: fine-tune XLM-R x5
    T->>H: publish ONNX INT8 bundles
    C->>P: new article
    P->>P: five models, CPU, no LLM
    Note over L,P: The LLM never runs in production.
```

Public corpora supplement the silver labels where they exist: WikiANN (bn+en)
and MultiCoNER for NER, Re-DocRED and SemEval-2010 Task 8 for relations. This
keeps general entity and relation competence that a domain-only silver set
would not provide.

## Stage reference

| # | Model | Level | In | Out | Registry key |
|---|---|---|---|---|---|
| 1 | Event Detector | document | text | `relevant` + score | `relevance` |
| 2 | Event Classifier | document | text | fired labels + scores | `event_type` |
| 3 | Evidence Selector | sentence pair | (target, sentence) | ranked sentences | `evidence` |
| 4 | Multilingual NER | token | text | typed spans | `ner` |
| 5 | Relation Extractor | entity pair | marked sentence | typed triples | `re` |

Full per-model documentation: [`ml/models/<name>/README.md`](../../ml/models/).

## Decision rules

Thresholds are not argmax. Each bundle ships the rule the evaluation actually
used, in `model_manifest.json`:

| Model | Rule |
|---|---|
| Detector | `p = softmax(logits)[1]; relevant = p >= thresholds['threshold']` |
| Classifier | `p = sigmoid(logits); fired[i] = p[i] >= thresholds[labels[i]]` |
| Selector | `score = softmax(logits)[1] over (condition, sentence); rank top-k` |
| NER | `argmax per token; aggregation_strategy='first'; BIO from id2label` |
| RE | `mark head/tail [E1]/[E2]; relation = id2label[argmax(softmax(logits))]` |

Serving reads these from the manifest rather than reimplementing them, so a
change to a decision rule at training time cannot silently diverge from what
production applies.

## Running it

```bash
make train    MODEL=event_detection     # one model
make evaluate MODEL=event_detection
make publish  MODEL=event_detection DRY_RUN=1
```

Configuration is per model in `ml/configs/*.yaml`, overridable by
`NEWSINTEL_<MODEL>_<KEY>` environment variables. The training modules are
percent-format: they run as scripts *and* generate the Colab notebooks in
`notebooks/colab_generic_ie/` via `make notebooks`.

GPU training is done in Colab (T4/L4/A100); CPU inference runs anywhere.

## Known weaknesses

- **Bengali lags English** at every stage, inherited from the teacher.
- **Sentence-local relation extraction** — cross-sentence relations are not
  modelled, and there is no coreference resolution.
- **Silver-label ceiling.** No human-annotated gold test set exists yet, so
  reported metrics measure agreement with the teacher, not ground truth. This
  is the single biggest caveat on every number in this repository.
- **Domain and region bound** to Bangladeshi public-safety reporting.
