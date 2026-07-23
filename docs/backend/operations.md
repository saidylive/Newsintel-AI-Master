# Backend operations

Operational reference for the FastAPI service and the LLM teacher pipeline —
article import, extraction runs, provider selection, and analytics.

Preserved from the pre-monorepo root README. Paths have been updated:
`backend/` is now `apps/backend/`, and `.env` now lives at the repository root.

For the architecture rather than the commands, see
[../architecture/application.md](../architecture/application.md).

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

Set `LLM_PROVIDER` in `.env`:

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

See [docs/bengali-extraction.md](bengali-extraction.md).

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

