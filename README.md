# NewsIntel AI

NewsIntel AI is an AI-assisted news-to-structured-data backend. The current milestone is the **Extracted Events Core**: importing news articles, creating extraction jobs, extracting structured public-safety events, validating outputs, promoting valid events, and exposing analytics APIs.

The project is intentionally backend-first. It does not include a frontend, chatbot, billing system, or RSS module yet.

## What It Does

The backend can:

- Import articles from CSV and JSONL.
- Normalize Bengali news article metadata.
- Create extraction jobs for articles.
- Prefilter likely event articles using English and Bengali keywords.
- Extract structured events with a replaceable LLM client:
  - `fake` for local tests and development
  - `ollama` for local LLM extraction
  - `openai` for hosted structured extraction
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

## LLM Providers

Set `LLM_PROVIDER` in `backend/.env`:

```bash
LLM_PROVIDER=fake
LLM_PROVIDER=ollama
LLM_PROVIDER=openai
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
- fake/OpenAI/Ollama extraction clients
- extraction job flow
- event promotion
- analytics
- ClickHouse sync with mocks

## More Documentation

- [Development setup](docs/development-setup.md)
- [Extraction schema](docs/extraction-schema.md)
- [Event taxonomy](docs/event-taxonomy.md)
- [Ollama extraction](docs/ollama-extraction.md)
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
