# NewsIntel AI

NewsIntel AI is an AI-assisted news-to-structured-data backend. The current milestone is the **Extracted Events Core**: importing news articles, creating extraction jobs, extracting structured public-safety events, validating outputs, promoting valid events, and exposing analytics APIs.

The project is intentionally backend-first. It does not include a frontend, chatbot, billing system, or RSS module yet.

## What It Does

The backend can:

- Preprocess Bangla news before LLM extraction with the standalone `newsintel_nlp` package.
- Import articles from CSV and JSONL.
- Normalize Bengali news article metadata.
- Create extraction jobs for articles.
- Prefilter likely event articles using English and Bengali keywords.
- Extract structured events with a replaceable LLM client:
  - `fake` for local tests and development
  - `ollama` for local LLM extraction
  - `openai` for hosted structured extraction
  - `groq` for fast hosted JSON-mode extraction
- Save raw extraction output to staging.
- Validate extraction schema and business rules before promotion.
- Promote valid events into final tables:
  - `news_events`
  - `event_entities`
  - `event_evidence`
- Run analytics from PostgreSQL, with optional ClickHouse support.
- Use notebooks for experimentation and quality review.

## Supported Event Types

- `road_accident`
- `crime`
- `fire_disaster`
- `unknown`

`unknown` can appear in extraction output but is not auto-promoted.

## Project Structure

```text
backend/
  app/
    api/                 FastAPI routers
    core/                config
    db/                  SQLAlchemy session/base
    models/              SQLAlchemy models
    schemas/             Pydantic schemas
    services/            import, extraction, Bengali utilities, analytics
    workers/             Celery tasks
  migrations/            Alembic migrations
  seed/                  sample CSV data
  tests/                 pytest suite
  pyproject.toml

docs/                    detailed setup and feature docs
notebooks/               exploration and quality review notebooks
data/                    local data files, ignored by git
```

## Requirements

- Python 3.11+
- PostgreSQL
- Redis
- Optional: Ollama
- Optional: ClickHouse

## Quick Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Create `backend/.env`:

```bash
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/newsintel_ai
REDIS_URL=redis://localhost:6379/0
ANALYTICS_BACKEND=postgres
LLM_PROVIDER=fake
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4.1-mini
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct
GROQ_API_KEY=
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_BASE_URL=https://api.groq.com/openai/v1
CLICKHOUSE_HOST=localhost
CLICKHOUSE_PORT=8123
CLICKHOUSE_USER=default
CLICKHOUSE_PASSWORD=
CLICKHOUSE_DATABASE=default
```

Create and migrate the database:

```bash
createdb newsintel_ai
alembic upgrade head
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Open API docs:

```text
http://localhost:8000/docs
```

## Import Articles

CSV:

```bash
curl -X POST http://localhost:8000/articles/import \
  -H "Content-Type: application/json" \
  -d '{"file_path": "seed/sample_articles.csv", "file_type": "csv"}'
```

JSONL:

```bash
curl -X POST http://localhost:8000/articles/import \
  -H "Content-Type: application/json" \
  -d '{"file_path": "data/articles.jsonl", "file_type": "jsonl"}'
```

The older CSV-only endpoint is still available:

```bash
curl -X POST "http://localhost:8000/articles/import-csv?file_path=seed/sample_articles.csv"
```

## Run Extraction

Create jobs for articles without jobs:

```bash
curl -X POST http://localhost:8000/extraction/jobs/create
```

Run one pending job:

```bash
curl -X POST http://localhost:8000/extraction/jobs/run-next
```

Run a batch:

```bash
curl -X POST "http://localhost:8000/extraction/jobs/run-batch?limit=10"
```

Test one article without promotion:

```bash
curl -X POST http://localhost:8000/extraction/test/1
```

Test one article specifically with Ollama:

```bash
curl -X POST http://localhost:8000/extraction/test-ollama/1
```

Test one article specifically with Groq:

```bash
curl -X POST http://localhost:8000/extraction/test-groq/1
```

## LLM Providers

Set `LLM_PROVIDER` in `backend/.env`:

```bash
LLM_PROVIDER=fake
LLM_PROVIDER=ollama
LLM_PROVIDER=openai
LLM_PROVIDER=groq
```

Use `fake` for deterministic local development and tests.

For Ollama:

```bash
ollama pull qwen2.5:7b-instruct
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:7b-instruct
```

For OpenAI:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
```

For Groq:

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile
```

## Bengali-First Extraction

The pipeline is optimized for Bengali news first:

- Bengali text cleaning
- Bengali digit and number-word normalization
- Bengali keyword prefiltering
- Bengali metric extraction for deaths, injuries, and arrests
- Bengali relative date resolution for `আজ`, `গতকাল`, and `পরশু`
- Bangladesh district alias normalization
- Bengali Ollama prompt selection when article language is `bn` or Bengali text is detected

See [docs/bengali-extraction.md](docs/bengali-extraction.md).

## Bangla NLP Pre-Extraction Package

The root `newsintel_nlp/` package is a production-oriented preprocessing layer for Bangla articles before Ollama or any other LLM extraction. Its core business rule is strict:

```text
No explicit numeric value = do not run event extraction.
```

Main modules:

- `cleaning.py`: `BanglaTextCleaner` removes HTML, URLs, invisible characters, boilerplate, normalizes Unicode and Bangla digits, and returns a `CleanedArticle`.
- `numbers.py`: `BanglaNumberNormalizer` converts Bangla digits and expressions such as `৫ লাখ টাকা` to `500000 টাকা`, and extracts `NumericMention` objects with context.
- `classifiers.py`: `TransformerClassifier` and `BanglaNNClassifier` wrap local Hugging Face/PyTorch sequence classifiers for category, numeric relevance, event detection, and event type.
- `numeric_relevance.py`: combines NN signals and rule-based numeric extraction; extraction only runs when numeric relevance, event detection, and explicit numeric mentions all pass.
- `event_detection.py`: detects event candidates using NN output plus Bangla trigger words.
- `deduplication.py`: `SameEventDetector` uses multilingual sentence embeddings for same-event similarity.
- `pipeline.py`: `BanglaNewsPreExtractionPipeline` produces the Ollama-ready payload.
- `validation.py`: `NumericEventValidator` removes extracted events that have no numeric values.

Install the NLP dependencies from the repo root:

```bash
pip install -r requirements.txt
```

Run the precheck example:

```bash
python examples/run_precheck.py
```

Train a classifier from JSONL:

```bash
python scripts/train_classifier.py \
  --train_file data/train_numeric_relevance.jsonl \
  --model_name xlm-roberta-base \
  --output_dir models/numeric_relevance \
  --labels not_numeric_event,numeric_event \
  --epochs 3 \
  --batch_size 8 \
  --max_length 512
```

Predict with a trained local classifier:

```bash
python scripts/predict_classifier.py \
  --model_path models/numeric_relevance \
  --labels not_numeric_event,numeric_event \
  --text "বাসচাপায় ৩ জন নিহত"
```

## Analytics

PostgreSQL analytics is the default:

```bash
ANALYTICS_BACKEND=postgres
```

ClickHouse can be enabled for analytics reads and promotion-time sync:

```bash
ANALYTICS_BACKEND=clickhouse
```

Create the ClickHouse table:

```bash
curl -X POST http://localhost:8000/analytics/clickhouse/create-table
```

Sync promoted events:

```bash
curl -X POST "http://localhost:8000/analytics/clickhouse/sync?limit=500"
```

Analytics endpoints:

- `GET /analytics/summary`
- `GET /analytics/by-district`
- `GET /analytics/by-date`
- `GET /analytics/by-event-type`

Filters include `event_type`, `event_subtype`, `district`, `division`, `start_date`, `end_date`, and `source`.

## Event Dashboard

The `frontend/` directory is a React + Vite dashboard that visualizes staging pipeline output.

### Run

Start the backend first (from `backend/`):

```bash
uvicorn app.main:app --reload
```

Then start the frontend (from `frontend/`):

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

### Pages

- **Overview** — total events, deaths, injuries, arrests; timeline; events by division and district
- **Accidents** — 27 incidents; subtype breakdown; deaths over time; deaths by district
- **Crime** — 33 incidents; subtype breakdown; victims over time; arrests by district
- **Disasters** — 41 incidents; flood/fire/storm/cyclone breakdown; deaths over time

Data is served from `data/staging/13_promotion_payload.parquet` and `data/staging/11_incidents_number_history.parquet` via the `/staging/events` and `/staging/metrics` API endpoints.

## Notebooks

The `notebooks/` directory contains experimentation workflows for:

- loading sample articles
- Bengali cleaning and sampling
- keyword prefilter tests
- Ollama extraction tests
- validation checks
- batch extraction experiments
- quality review and aggregation
- JSONL import comparison

Start Jupyter:

```bash
cd backend
source .venv/bin/activate
cd ..
jupyter notebook
```

See [notebooks/README.md](notebooks/README.md).

## Distilled Models (LLM-free extraction)

A second track distills the LLM pipeline into **five small multilingual models** that run
on CPU at $0/document — no LLM at serve time, no manual annotation. They are published as
INT8 ONNX bundles on Hugging Face:

| Stage | Model | Repo |
|---|---|---|
| 1 · gate | relevance (keep/drop) | [`saidylive/newsintel-relevance`](https://huggingface.co/saidylive/newsintel-relevance) |
| 2 · router | event type (accident/disaster/crime) | [`saidylive/newsintel-event-type`](https://huggingface.co/saidylive/newsintel-event-type) |
| 3 · evidence | target-conditioned sentence selection | [`saidylive/newsintel-evidence`](https://huggingface.co/saidylive/newsintel-evidence) |
| 4 · entities | NER, 13 types | [`saidylive/newsintel-ner`](https://huggingface.co/saidylive/newsintel-ner) |
| 5 · relations | relation extraction, 19 types | [`saidylive/newsintel-re`](https://huggingface.co/saidylive/newsintel-re) |

```
document → relevance → event-type → evidence → NER → RE → KG → structured event JSON
```

Each bundle is **self-describing**: a `model_manifest.json` carries the task, labels,
thresholds, max length, and the exact decision rule, so a serving process consumes the
model without importing any training code.

**Three packages, one spine:**

- `newsintel_staging/extract/` — the deterministic extraction library (sentence splitting,
  NER assembly, Bengali number rules, location/vehicle canonicalisation, KG validation).
  Stdlib-only; NER/RE model calls are injected. Shared by batch and online.
- `newsintel_serving/` — CPU/ONNX online serving (`ServingPipeline`, FastAPI `/extract`).
  See [newsintel_serving/README.md](newsintel_serving/README.md).
- `notebooks/colab_generic_ie/` — training + the batch orchestrator (notebook 00 runs the
  whole funnel with per-stage EDA and monitoring).
  See [notebooks/colab_generic_ie/README.md](notebooks/colab_generic_ie/README.md).

### Export → publish → serve

```bash
pip install onnxruntime
python scripts/export_onnx.py                                  # all 5 → INT8 ONNX
python scripts/publish_models.py --namespace <hf-user>         # dry run: manifests + cards
python scripts/smoke_test_serving.py --compare --limit 100     # validate ONNX == notebook
python scripts/publish_models.py --namespace <hf-user> --publish
```

Serving pulls a **pinned revision** — never a floating `main`:

```python
from newsintel_serving import ServingPipeline
p = ServingPipeline.from_source(namespace="saidylive", revision={"relevance": "<sha>", ...})
p.process(article_text, article_id="a1", published_at="2024-07-02")
```

Models are trained on **silver (LLM-generated) labels** — metrics measure agreement with a
teacher LLM, not human ground truth. See the model cards for limitations.

## License

This repository is **dual-licensed**:

| What | License | File |
|---|---|---|
| Source code | **Apache-2.0** | [LICENSE](LICENSE) |
| Model weights, ONNX bundles, derived data | **CC BY-NC 4.0** | [LICENSE-MODELS](LICENSE-MODELS) |

So the pipeline code is free to use commercially, while the published models remain
non-commercial. That split reflects provenance: the code is original work, but the models
are trained on copyrighted news text with LLM-distilled labels.

Third-party: base model XLM-RoBERTa-base (MIT); gazetteer derived from GeoNames (CC BY 4.0);
training corpus `bd_eng_news_daily` (publisher copyright, not redistributed).

## Tests

Run all backend tests:

```bash
cd backend
pytest
```

Current coverage includes:

- schema validation
- CSV and JSONL imports
- Bengali utilities
- keyword prefiltering
- fake/OpenAI/Ollama/Groq extraction clients
- extraction job flow
- event promotion
- analytics
- ClickHouse sync with mocks

## More Documentation

- [Development setup](docs/development-setup.md)
- [Extraction schema](docs/extraction-schema.md)
- [Event taxonomy](docs/event-taxonomy.md)
- [Ollama extraction](docs/ollama-extraction.md)
- [Groq extraction](docs/groq-extraction.md)
- [Bengali extraction](docs/bengali-extraction.md)
- [JSONL import](docs/jsonl-import.md)

## Current Scope

Implemented:

- Extracted events backend core
- Bengali-first extraction helpers
- CSV and JSONL import
- LLM client abstraction
- PostgreSQL analytics
- Optional ClickHouse analytics
- Notebooks for experimentation

Not implemented yet:

- frontend dashboard
- chatbot
- billing
- RSS ingestion
- user authentication and multi-tenant product workflows
