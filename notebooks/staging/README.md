# NewsIntel AI — Event Extraction Staging Pipeline

A notebook-based pipeline that turns the 13,674 English Bangladesh-publisher
news articles (`sanjidh090/resultpf` on Kaggle) into structured, clustered
incidents for four target event types: **accident**, **disaster**,
**crop_report**, and **crime**.

The pipeline is **research-grade**, not production. When the logic stabilizes
it graduates into the FastAPI backend; today it lives only in notebooks
under this directory + a companion Python package `newsintel_staging/`
(to be scaffolded in a later step).

## Hard rules

1. **No databases between stages.** Every stage reads and writes parquet or
   JSONL files in `data/staging/`. See [`../../data/staging/README.md`](../../data/staging/README.md)
   for the file naming convention and schema-of-record.
2. **Backend is read-only.** The staging pipeline does not modify
   `backend/app/` or its schemas. New Pydantic models, LLM clients, prompts,
   the GeoNames resolver, clustering, and incident schemas all live in the
   forthcoming `newsintel_staging/` package, not in the backend.
3. **Idempotent.** Re-running any notebook produces the same parquet output
   (same schema, same row count for a given input) so the pipeline can be
   resumed at any stage. The only file that grows on re-run is
   `data/llm_calls/llm_calls.jsonl`, which is an append-only history of
   every LLM call.
4. **English-only.** The Kaggle dataset is English. None of the backend's
   Bengali utilities (`backend/app/services/bengali/*`) are used.
5. **Decoupled LLM clients.** The staging pipeline's Pass-1 / Pass-2 clients
   wrap the `groq` / `openai` SDKs directly. They do **not** subclass or
   import `backend/app/services/extraction/client.py:LLMExtractionClient`.
   This is intentional — see Step 2 design doc, Q12.

## Run order

The notebooks are numbered to run top-to-bottom. Each one is its own
self-contained unit of work; stop and inspect outputs before moving to the
next.

| #  | Notebook                              | What it does                                                      |
|----|---------------------------------------|-------------------------------------------------------------------|
| 00 | `00_download_kaggle_dataset.ipynb`    | Download the Kaggle dataset into `data/kaggle/`.                  |
| 01 | `01_ingest_normalize.ipynb`           | Kaggle CSV → canonical `CanonicalArticle` parquet (13,674 rows).  |
| 02 | `02_clean_dedup.ipynb`                | Whitespace trim, body-hash dedup, drop empty bodies.              |
| 03 | `03_pass1_classification.ipynb`       | LLM Pass-1: classify each article into `{accident, disaster, crop_report, crime, none}`. |
| 04 | `04_pass1_review.ipynb`               | Filter to articles with a target event type. No LLM calls.        |
| 05 | `05_pass2_accident.ipynb`             | LLM Pass-2: structured `AccidentEvent` extraction.                |
| 06 | `06_pass2_disaster.ipynb`             | LLM Pass-2: structured `DisasterEvent` extraction.                |
| 07 | `07_pass2_crop_report.ipynb`          | LLM Pass-2: structured `CropReport` extraction.                   |
| 07b | `07b_pass2_crime.ipynb`              | LLM Pass-2: structured `CrimeEvent` extraction.                   |
| 08 | `08_verification.ipynb`               | Span existence + numeric range sanity checks per type.            |
| 09 | `09_location_resolution.ipynb`        | Resolve location text → GeoNames `BD.txt` → lat/lon.              |
| 10 | `10_number_normalization.ipynb`       | Normalize and span-verify numeric values per event.               |
| 11 | `11_clustering.ipynb`                 | Build incidents per type (one parquet each, nested members col).  |
| 12 | `12_evaluation.ipynb`                 | Intrinsic metrics — no ground truth. Confidence dists, pass rates, cost. |
| 13 | `13_promotion_payload.ipynb`          | Final per-incident records ready for a future backend importer.   |
| 99 | `99_cost_quality_dashboard.ipynb`     | Cross-stage cost + quality dashboard (LLM spend, error rates).    |

## Notebook template

Every numbered notebook (except 00, which already does its job) follows
the same 7-section structure:

1. **Purpose** — one paragraph: what this notebook does and why.
2. **Setup** — `from notebooks.staging._shared import setup; setup()` and any extra imports.
3. **Inputs** — list of input file paths with expected schema.
4. **Outputs** — list of output file paths with the schema the notebook will produce.
5. **Work** — the actual stage logic. Calls into `newsintel_staging.pipeline.<module>`.
6. **Sanity checks** — assertions and quick statistics confirming the stage ran correctly.
7. **Inspection** — tables / plots for human review of the stage output.

## Intermediate file layout

```
data/
├── kaggle/sanjidh090__resultpf/bd_eng_news_daily.csv   # input (from notebook 00)
├── llm_calls/llm_calls.jsonl                           # append-only LLM call log
└── staging/
    ├── 01_canonical_articles.parquet
    ├── 02_cleaned_articles.parquet
    ├── 02_dedup_report.json
    ├── 03_pass1_results.parquet
    ├── 04_pass1_filtered.parquet
    ├── 05_pass2_accident.parquet
    ├── 06_pass2_disaster.parquet
    ├── 07_pass2_crop_report.parquet
    ├── 08_verified_events.parquet
    ├── 08_verification_report.json
    ├── 09_located_events.parquet
    ├── 10_normalized_events.parquet
    ├── 11_incidents_accident.parquet
    ├── 11_incidents_disaster.parquet
    ├── 11_incidents_crop_report.parquet
    ├── 11_incidents_number_history.parquet
    ├── 12_evaluation_metrics.json
    └── 13_promotion_payload.parquet
```

`data/` is git-ignored; downloaded data and intermediate artifacts stay
on your machine.

## Conventions

- **Imports.** Every notebook starts with
  `from _shared import setup; paths = setup()`.
  This requires the kernel's working directory to be `notebooks/staging/`
  (Jupyter's default when you open the notebook directly). `_shared`
  handles `sys.path` (adds repo root so `newsintel_staging.*` imports
  resolve), `.env` loading, autoreload, `nest_asyncio`, and a logging
  baseline.
- **Paths.** Notebooks never hardcode paths. They read constants from
  `_shared.paths` (after the package lands, this will re-export from
  `newsintel_staging.io_paths`).
- **Idempotency.** Each notebook overwrites its output parquet on re-run.
- **Cost tracking.** Any cell that calls an LLM appends one row to
  `data/llm_calls/llm_calls.jsonl` via the cost tracker (introduced when
  notebook 03 is filled in).
