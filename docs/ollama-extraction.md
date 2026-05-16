# Ollama Extraction

NewsIntel AI can run event extraction against a local Ollama model through `OllamaExtractionClient`.

## Install Ollama

Install Ollama from:

```text
https://ollama.com/download
```

Start the local Ollama service if it is not already running:

```bash
ollama serve
```

The default API URL is:

```bash
http://localhost:11434
```

## Pull a Model

Recommended starting model:

```bash
ollama pull qwen2.5:7b-instruct
```

Other reasonable local options:

- `qwen2.5:14b-instruct`: better extraction quality, higher memory usage.
- `llama3.1:8b-instruct`: general-purpose fallback.
- `mistral:7b-instruct`: smaller and faster, but may be less reliable with strict JSON.

Use a model that supports instruction following and JSON/schema-constrained output well.

## Environment

Set these values in `backend/.env`:

```bash
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct
```

Keep the rest of the backend settings as usual:

```bash
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/newsintel_ai
REDIS_URL=redis://localhost:6379/0
```

Install dependencies after pulling the latest code:

```bash
cd backend
pip install -e ".[dev]"
```

## Test One Article

Import or create an article first, then run:

```bash
curl -X POST http://localhost:8000/extraction/test-ollama/1
```

This endpoint calls Ollama for one article and returns:

- parsed `ArticleEventExtractionResult`
- validation status
- raw Ollama response payload

It does not write to final event tables and does not promote anything.

## Job Flow

When `LLM_PROVIDER=ollama`, normal extraction jobs use `OllamaExtractionClient`:

```bash
curl -X POST http://localhost:8000/extraction/jobs/create
curl -X POST "http://localhost:8000/extraction/jobs/run-next"
```

The worker still uses the same safety path:

1. keyword prefilter
2. Ollama structured extraction
3. raw output saved to staging
4. Pydantic validation
5. business-rule validation
6. promotion only when valid

If Ollama is not reachable, the job is marked failed or retried according to the retry limit, and the error message is stored on the job.

## Prompt And Schema

The Ollama client passes `ArticleEventExtractionResult.model_json_schema()` as the structured output format and uses temperature `0`.

The prompt instructs the model to:

- act as a strict JSON news event extraction engine
- extract only explicit facts
- support `road_accident`, `crime`, `fire_disaster`, and `unknown`
- avoid guessing
- never infer numbers
- include evidence sentences from the article
- use the article `published_at`, `title`, and `body`

## Limitations

Local models are useful for privacy, cost control, and offline development, but they are less predictable than hosted structured-output models. Common issues include:

- invalid JSON despite schema instructions
- missing evidence sentences
- invented locations or counts
- weaker Bangla extraction depending on model choice
- lower consistency across repeated runs

## Why Staging And Validation Are Required

Raw LLM output must never become final event data directly. NewsIntel AI stores extraction output in `extracted_event_staging`, validates it with Pydantic, applies business rules, and only then promotes valid records to final event tables.

This protects the final analytics tables from malformed JSON, unsupported event types, inferred counts, missing locations, and low-confidence extractions.
