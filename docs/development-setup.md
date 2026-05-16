# Development Setup

## Requirements

- Python 3.11+
- PostgreSQL
- Redis

## Environment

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

Use `LLM_PROVIDER=fake` for local development. Use `LLM_PROVIDER=openai` only when `OPENAI_API_KEY` is configured.
Use `LLM_PROVIDER=ollama` for local LLM extraction through Ollama.

## Install

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Database

```bash
createdb newsintel_ai
alembic upgrade head
```

## Run API

```bash
uvicorn app.main:app --reload
```

## Run Worker

```bash
celery -A app.workers.celery_app.celery_app worker --loglevel=info
```

## Seed Import

```bash
curl -X POST "http://localhost:8000/articles/import-csv?file_path=seed/sample_articles.csv"
curl -X POST http://localhost:8000/extraction/jobs/create
curl -X POST "http://localhost:8000/extraction/jobs/run-batch?limit=5"
```

## Enable OpenAI Extraction

Set these variables in `backend/.env`:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
```

The OpenAI client uses `ArticleEventExtractionResult` as its structured output target. The prompt tells the model to extract only explicit facts, support only `road_accident`, `crime`, and `fire_disaster`, include evidence sentences, return `has_event=false` for unsupported articles, never infer counts, and use `null` for unknown scalar values.

For a single-article smoke test:

```bash
curl -X POST http://localhost:8000/extraction/test/1
```

Production job runs save both:

- `raw_output`: parsed structured extraction used for validation and promotion.
- `raw_response`: raw provider response metadata/output for audit and debugging.

## ClickHouse Analytics

PostgreSQL analytics is the default:

```bash
ANALYTICS_BACKEND=postgres
```

To enable ClickHouse reads and promotion-time sync:

```bash
ANALYTICS_BACKEND=clickhouse
CLICKHOUSE_HOST=localhost
CLICKHOUSE_PORT=8123
CLICKHOUSE_USER=default
CLICKHOUSE_PASSWORD=
CLICKHOUSE_DATABASE=default
```

Create the analytics table:

```bash
curl -X POST http://localhost:8000/analytics/clickhouse/create-table
```

Backfill/sync promoted events:

```bash
curl -X POST "http://localhost:8000/analytics/clickhouse/sync?limit=500"
```

When `ANALYTICS_BACKEND=clickhouse`, analytics endpoints query `fact_news_events`. If ClickHouse is unavailable or a query fails, the API logs the error and falls back to PostgreSQL analytics.

## Tests

```bash
pytest
```
