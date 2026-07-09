# notebooks/colab_generic_ie — Low-Resource Generic IE Pipeline (Google Colab)

A Colab-targeted, public-dataset-augmented pipeline that distills your existing
LLM-generated event JSON into small multilingual (Bangla + English) models:
NER → Relation Extraction → Knowledge Graph → generic JSON event extraction →
CPU-deployable package. **No LLM in production; no manual annotation.**

Related but distinct from `notebooks/kg/` (the local Ollama/MPS distillation
track): this series adds public datasets (WikiANN, MultiCoNER, DocRED),
dictionary weak labels, ONNX/INT8 export, and a FastAPI inference package.

## Paths

The repo is assumed to be synced to Google Drive; every notebook mounts Drive
automatically and reads the existing pipeline state directly:

```
DRIVE_ROOT = /content/drive/MyDrive
REPO_DIR   = {DRIVE_ROOT}/newsintel-ai        (override with NEWSINTEL_ROOT)
DATA_DIR   = {REPO_DIR}/data/staging          ← input: pass-2 event parquets + cleaned articles
LLM_DIR    = {REPO_DIR}/data/llm_calls        ← input: LLM teacher log
```

Silver labels come straight from the staging pass-2 parquets
(`05_pass2_accident`, `06_pass2_disaster`, `07_pass2_crop_report`,
`07b_pass2_crime` — dryruns excluded); `data/events/` JSON is an optional
extra drop-zone. Articles for notebook 07 come from
`02_cleaned_articles.parquet`. All *outputs* are namespaced under `generic/`
so nothing collides with the existing staging pipeline:

```
data/generic/public/      data/generic/processed/
models/generic/ner/       models/generic/re/      models/generic/kg/
reports/generic/          artifacts/generic/
```

## Run order

| # | Notebook | Output |
|---|----------|--------|
| 01 | `01_setup_and_data_download` | `data/generic/public/` — WikiANN bn+en, MultiCoNER, DocRED, SemEval-2010-8 (TACRED fallback), gazetteer seed |
| 02 | `02_prepare_generic_ner_dataset` | `data/generic/processed/ner_*.jsonl` — unified 23-label BIO (public + dict weak labels + pass-2 silver) |
| 03 | `03_train_generic_ner_model` | `models/generic/ner/xlmr_generic_ner/` + seqeval metrics + `predict_entities()` |
| 04 | `04_prepare_relation_extraction_dataset` | `data/generic/processed/re_*.jsonl` — 19 relations, `[E1]/[E2]` marked, 1:2 negatives |
| 05 | `05_train_generic_re_model` | `models/generic/re/xlmr_generic_re/` + confusion matrix + `predict_relation()` |
| 06 | `06_kg_builder_and_entity_linking` | `models/generic/kg/*.csv`, `artifacts/generic/kg_graph.html`, Neo4j CSVs, entity linking |
| 07 | `07_generic_json_extraction_pipeline` | `artifacts/generic/sample_extracted_events.jsonl` — end-to-end, config-driven event types |
| 08 | `08_evaluation_and_error_analysis` | `reports/generic/*_errors.csv`, `e2e_eval_summary.json` vs pass-2 silver reference |
| 09 | `09_low_resource_export_and_inference_api` | ONNX+INT8, latency benchmark, `artifacts/generic/newsintel_generic_extractor.zip` (FastAPI) |

Validated against the local repo state: the silver loaders produce **8,129
NER sentences**, **7,050 RE pairs (+2:1 negatives)**, and **37,320 KG
triples** from the current pass-2 parquets.

## Colab usage

Upload a notebook to Colab (GPU runtime recommended for 03/05) and run
top-to-bottom — each notebook mounts Drive itself. If the repo lives
elsewhere, set `NEWSINTEL_ROOT` before the first cell. If no staging parquets
are found, notebooks fall back to `data/events/` JSON, then to placeholder
samples with `TODO` markers, so everything still runs end-to-end.

Defaults are Colab-small (2 epochs, batch 16, `xlm-roberta-base`); each
training notebook has a `CFG` dict at the top for larger runs or the
`distilbert-base-multilingual-cased` alternative.

## Editing the notebooks

The `.ipynb` files are **generated** — edit the jupytext percent-format
sources in `src/` and rebuild:

```bash
python notebooks/colab_generic_ie/build_notebooks.py
```
