# notebooks/colab_generic_ie — Generic Document-Intelligence Pipeline (Google Colab)

A Colab-targeted, LLM-free pipeline that distills your existing LLM-generated
event JSON (+ public datasets) into a stack of small **multilingual (Bangla +
English)** models. It covers the full modern document-intelligence chain —
relevance → event typing → evidence selection → NER → relation extraction →
knowledge graph → structured JSON — and exports **CPU-deployable ONNX/INT8 +
FastAPI** packages. **No LLM in production; no manual annotation.**

The LLM (staging Pass-1/Pass-2) is used only as a *teacher* to generate silver
labels; every model here runs on CPU/GPU at $0/doc.

## The pipeline

```
Document
  → 13  Relevance Classifier      relevant vs not (first gate)
  → 10  Event-Type Classifier     accident / disaster / crime (multi-label)
  → 12  Sentence-Evidence Selector target-conditioned sentence selection
  → 03  Generic NER               11 entity types (23 BIO labels incl. O)
  → 05  Relation Extraction       19 relations
  → 06  Knowledge Graph           entity-linked triples
  → 07  Generic JSON Extraction   the assembled event record
  → Vector store + SQL + Graph    → RAG / analytics / copilot
```

Build/train order differs from this inference order — see [Run order](#run-order).

## Paths

Every notebook mounts Google Drive and reads the existing pipeline state:

```
DRIVE_ROOT = /content/drive/MyDrive
REPO_DIR   = {DRIVE_ROOT}/newsintel-ai        (override with NEWSINTEL_ROOT)
DATA_DIR   = {REPO_DIR}/data/staging          ← inputs: Pass-1/2 parquets + article bodies
LLM_DIR    = {REPO_DIR}/data/llm_calls        ← input: LLM teacher log
```

**Silver labels** come from the staging parquets — Pass-1 flags
(`03_pass1_results.parquet`: `no_event`, `has_accident/disaster/crop_report/crime`)
and Pass-2 events (`05/06/07/07b_pass2_*.parquet`, dryruns excluded). Article
bodies come from `02b_prefilter_results.parquet` (the ~46k prefilter set) with a
fallback to `02_cleaned_articles.parquet`. `data/events/` JSON is an optional
extra drop-zone.

**All outputs** are namespaced under `generic/` so nothing collides with staging:

```
data/generic/public/       data/generic/processed/
models/generic/{relevance,event_type,ner,re,kg,evidence}/
reports/generic/           artifacts/generic/
```

## Notebooks (build order)

| # | Notebook | Role | Key output |
|---|----------|------|-----------|
| **00** | **`00_full_pipeline_orchestrator`** | **run the whole funnel end-to-end** | `pipeline_extracted_events.jsonl` + `pipeline_funnel.json`; per-stage EDA + monitoring |
| 01 | `01_setup_and_data_download` | download public data | WikiANN bn+en, MultiCoNER (conll), Re-DocRED, SemEval-2010-8, gazetteer seed |
| 02 | `02_prepare_generic_ner_dataset` | NER dataset | `ner_*.jsonl` — unified 23-label BIO (public + dict weak labels + Pass-2 silver) |
| 03 | `03_train_generic_ner_model` | **NER model** | `models/generic/ner/…` + seqeval + `predict_entities()` |
| 04 | `04_prepare_relation_extraction_dataset` | RE dataset | `re_*.jsonl` — 19 relations, `[E1]/[E2]` marked, 1:2 negatives |
| 05 | `05_train_generic_re_model` | **RE model** | `models/generic/re/…` + confusion matrix + `predict_relation()` |
| 06 | `06_kg_builder_and_entity_linking` | **KG** | `models/generic/kg/*.csv`, `kg_graph.html`, Neo4j CSVs, entity linking |
| 07 | `07_generic_json_extraction_pipeline` | **end-to-end extractor** | `sample_extracted_events.jsonl`; GPU-batched; consumes `event_type_scores.parquet` |
| 08 | `08_evaluation_and_error_analysis` | e2e eval | `reports/generic/*` vs Pass-2 silver, id-aligned |
| 09 | `09_low_resource_export_and_inference_api` | export | ONNX+INT8 + FastAPI zip for the NER/RE extractor |
| 10 | `10_event_type_classifier` | **event-type model** | multi-label XLM-R (accident/disaster/crime) → `event_type_scores.parquet` |
| 11 | `11_prepare_sentence_evidence_dataset` | evidence dataset | target-conditioned `(target, sentence)` rows from NewsIntel+Re-DocRED+FEVER+HotpotQA |
| 12 | `12_train_generic_sentence_evidence_model` | **evidence selector** | XLM-R pair classifier + `select_evidence()` + ONNX/INT8 + FastAPI |
| 13 | `13_train_generic_relevance_classifier` | **relevance gate** | binary XLM-R (recall-tuned) → `relevance_scores.parquet` |

## Run order

**Build / train** (each independent once its dataset exists):
```
data:   01 → 02, 04, 11
models: 03 (NER), 05 (RE), 06 (KG), 10 (event-type), 12 (evidence), 13 (relevance)
```

**Inference pipeline** (the order things actually run at serve time):
```
13 relevance → 10 event-type → 12 evidence → 07 extraction (uses 03/05/06) → 08 eval → 09 export
```
Downstream notebooks read the upstream score parquets: `07` types articles from
`event_type_scores.parquet` (nb10); `relevance_scores.parquet` (nb13) gates which
documents proceed.

**Notebook 00 runs that entire inference chain in one place.** Once the models
(03/05/06/10/12/13) are trained, open `00_full_pipeline_orchestrator` and run
top-to-bottom to drive the full funnel:
```
raw ~765k → clean+dedup → prefilter ~46k → relevance → event-type
          → evidence → NER→RE→KG→JSON → structured events
```
It reuses the staging `ingest/clean/prefilter` code (imported from the repo) for
the raw→46k stages and the trained model artifacts for the rest. Every stage
**explores** its data (distributions, samples), is **monitored** (time,
throughput, peak GPU, rows in→out), and is **resumable** (skips to a cached
parquet unless `CFG["force"][stage]`). The run ends with a funnel table + bar
chart and a `pipeline_funnel.json` report. It **orchestrates only — it does not
train**; use the numbered notebooks to (re)train a model.

## Model scorecard

Measured on the current repo/Drive state (balanced datasets, XLM-R base):

| Model | nb | Metric |
|-------|----|--------|
| **NER** (11 types, 23 BIO labels) | 03 | seqeval **F1 0.84** — DISASTER 0.97, VEHICLE 0.93, CRIME 0.92, PERSON 0.91, LOCATION 0.82, ORG 0.77 |
| **Relation Extraction** (19) | 05 | accuracy **0.94**, macro-F1 **0.78** |
| **Knowledge Graph** | 06 | ~42k triples, entity-linked (bn↔en aliases + gazetteer) |
| **Sentence-Evidence Selector** | 12 | NewsIntel ranking **MRR 0.886**, ATTRIBUTE **Recall@5 0.944**, ROC-AUC 0.887; Bengali `death_count` demo 0.69 vs 0.06 |
| **Event-Type Classifier** | 10 | multi-label on Pass-1 `has_*` silver (accident/disaster/crime); benchmark printed on run |
| **Relevance Gate** | 13 | binary on Pass-1 `no_event`; threshold tuned to recall-floor 0.97; benchmark printed on run |

The evidence selector is trained on 4 sources (NewsIntel EVENT/ATTRIBUTE,
Re-DocRED RELATION, FEVER CLAIM, HotpotQA QUESTION), so it generalizes beyond
news to reports, research, legal, and RAG re-ranking — the target is passed at
inference (`select_evidence(document, target, target_type, …)`).

## Colab usage

Open a notebook, pick a **GPU runtime**, run top-to-bottom — each mounts Drive
itself. Set `NEWSINTEL_ROOT` if the repo lives elsewhere. Missing staging
parquets fall back to `data/events/` JSON, then to built-in demo samples, so
every notebook runs end-to-end.

Each training notebook has a `CFG` dict at the top. Batch-size guidance for the
XLM-R base trainers (10/12/13):

| GPU (VRAM) | batch_size | grad_accum | notes |
|---|---|---|---|
| T4 (16 GB, free) | 8 | 4 | `gradient_checkpointing=True` if OOM |
| L4 (24 GB) | 16 | 2 | |
| A100 (40 GB) | 32–48 | 1 | |
| A100/H100 (80 GB) | 96–128 | 1 | ↑ `lr`→~4e-5 + warmup; or use `xlm-roberta-large` for a quality bump |

## Editing the notebooks

The `.ipynb` files are **generated**. Their sources moved out of `src/` and into
the canonical `ml/` tree in the monorepo restructure — edit the jupytext
percent-format module and rebuild:

```bash
make notebooks          # or: python -m ml.tools.build_notebooks
```

| Notebook | Source module |
|---|---|
| `00_full_pipeline_orchestrator` | `pipelines/full_pipeline.py` |
| `01_setup_and_data_download` | `ml/preprocessing/download_public_datasets.py` |
| `02_prepare_generic_ner_dataset` | `ml/preprocessing/prepare_ner_dataset.py` |
| `03_train_generic_ner_model` | `ml/training/train_ner.py` |
| `04_prepare_relation_extraction_dataset` | `ml/preprocessing/prepare_re_dataset.py` |
| `05_train_generic_re_model` | `ml/training/train_relation_extractor.py` |
| `06_kg_builder_and_entity_linking` | `ml/inference/kg_builder.py` |
| `07_generic_json_extraction_pipeline` | `pipelines/extraction_pipeline.py` |
| `08_evaluation_and_error_analysis` | `ml/evaluation/evaluate_all.py` |
| `09_low_resource_export_and_inference_api` | `ml/inference/export_and_serve.py` |
| `10_event_type_classifier` | `ml/training/train_event_classifier.py` |
| `11_prepare_sentence_evidence_dataset` | `ml/preprocessing/prepare_evidence_dataset.py` |
| `12_train_generic_sentence_evidence_model` | `ml/training/train_evidence_selector.py` |
| `13_train_generic_relevance_classifier` | `ml/training/train_event_detector.py` |

The numeric prefixes are the *build* order and are kept so existing Colab
bookmarks keep working; the *inference* order is
relevance → event_type → evidence → ner → re.

## CPU deployment

Notebooks 09 and 12 export **ONNX + INT8** (via `torch.onnx` + `onnxruntime`,
no `optimum`) and write a **FastAPI** package. The evidence API (`/evidence`,
`/health`) serves INT8 → fp32-ONNX → PyTorch, whichever artifact is present.
```
