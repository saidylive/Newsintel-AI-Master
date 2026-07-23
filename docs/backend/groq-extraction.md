# Groq Extraction

NewsIntel AI can run event extraction against the Groq hosted inference API through `GroqExtractionClient`. The client uses Groq's structured JSON-schema output mode so the same `ArticleEventExtractionResult` schema flows through staging, validation, and promotion unchanged.

## Get an API Key

Create a Groq account and an API key:

```text
https://console.groq.com/keys
```

Keys start with `gsk_`.

## Pick a Model

Recommended Groq models for structured extraction:

- `llama-3.3-70b-versatile`: default. Strong JSON adherence and good Bangla coverage.
- `llama-3.1-70b-versatile`: similar quality, slightly older.
- `llama-3.1-8b-instant`: cheapest and fastest. Less reliable on Bengali extraction.
- `mixtral-8x7b-32768`: long-context fallback for very large articles.

Free-tier rate limits apply; check the Groq dashboard before running large batches.

## Environment

Set these values in `backend/.env`:

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile
```

Install dependencies:

```bash
cd backend
pip install -e ".[dev]"
```

The `groq` Python client is required (`groq>=0.13.0` is declared in `pyproject.toml`).

## Test One Article

Import or create an article first, then run:

```bash
curl -X POST http://localhost:8000/extraction/test-groq/1
```

This endpoint calls Groq for one article and returns:

- parsed `ArticleEventExtractionResult`
- validation status
- raw Groq response payload

It does not write to final event tables and does not promote anything.

## Job Flow

When `LLM_PROVIDER=groq`, normal extraction jobs use `GroqExtractionClient`:

```bash
curl -X POST http://localhost:8000/extraction/jobs/create
curl -X POST "http://localhost:8000/extraction/jobs/run-next"
```

The worker still uses the same safety path:

1. keyword prefilter
2. Groq structured extraction
3. raw output saved to staging
4. Pydantic validation
5. business-rule validation
6. promotion only when valid

If Groq is unreachable or returns invalid JSON, the job is marked failed or retried according to the retry limit, and the error message is stored on the job.

## Prompt And Schema

The Groq client passes `ArticleEventExtractionResult.model_json_schema()` via the `json_schema` response format and uses temperature `0`.

The prompt instructs the model to:

- act as a strict JSON news event extraction engine
- extract only explicit facts
- support `road_accident`, `crime`, `fire_disaster`, and `unknown`
- avoid guessing and never infer numbers
- include evidence sentences from the article

When the article is detected as Bengali (either `language=bn` or Bengali characters in title/body), the system prompt and user prompt switch to Bengali variants so evidence sentences stay in the original script.

## Notebook

`notebooks/03_groq_event_extraction_test.ipynb` runs a single article through `GroqExtractionClient` for quick experimentation.

## Why Staging And Validation Are Required

Raw LLM output must never become final event data directly. NewsIntel AI stores extraction output in `extracted_event_staging`, validates it with Pydantic, applies business rules, and only then promotes valid records to final event tables.

This protects the final analytics tables from malformed JSON, unsupported event types, inferred counts, missing locations, and low-confidence extractions.
