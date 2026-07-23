# NewsIntel AI Extraction Notebooks

These notebooks are for experimenting with the extracted event pipeline before running production workers.

## Install Dependencies

From the backend directory:

```bash
cd backend
pip install -e ".[dev]"
python -m ipykernel install --user --name newsintel-ai --display-name "NewsIntel AI"
```

Start Jupyter from the repository root:

```bash
jupyter notebook
```

## Data Setup

The notebooks expect:

```text
data/sample_articles.csv
```

For local testing you can copy the backend seed file:

```bash
mkdir -p data
cp apps/backend/seed/sample_articles.csv data/sample_articles.csv
```

Notebook 01 creates:

```text
data/sample_20_articles.csv
```

Notebook 05 creates:

```text
data/extraction_outputs/ollama_extraction_results.jsonl
data/extraction_outputs/ollama_extraction_results.csv
```

## Ollama Setup

Install Ollama:

```text
https://ollama.com/download
```

Start the service:

```bash
ollama serve
```

Pull the recommended model:

```bash
ollama pull qwen2.5:7b-instruct
```

Optional `.env` values:

```bash
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct
```

Recommended local models:

- `qwen2.5:7b-instruct`: good starting point for structured extraction.
- `qwen2.5:14b-instruct`: better quality when hardware allows.
- `llama3.1:8b-instruct`: reasonable general fallback.
- `mistral:7b-instruct`: fast, but often less reliable for strict JSON.

## Groq Setup

Groq offers fast hosted inference for the same extraction pipeline. Get an API key at <https://console.groq.com/keys> and add it to `backend/.env`:

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile
```

Recommended Groq models for JSON-mode extraction:

- `llama-3.3-70b-versatile`: default, strong JSON adherence.
- `llama-3.1-8b-instant`: cheapest and fastest, less reliable on Bengali.

Notebook `03_groq_event_extraction_test.ipynb` runs a single article through `GroqExtractionClient`.

## Notebook Order

General extraction notebooks:

1. `01_load_sample_articles.ipynb`: load and normalize sample article CSV.
2. `02_keyword_prefilter_test.ipynb`: test English and Bangla keyword prefiltering.
3. `03_ollama_event_extraction_test.ipynb`: run one article through local Ollama structured extraction.
   `03_groq_event_extraction_test.ipynb`: same flow against hosted Groq.
4. `04_validate_extracted_events.ipynb`: validate one extracted result with business rules.
5. `05_batch_extraction_experiment.ipynb`: run Ollama extraction over the sample set and save JSONL/CSV outputs.
6. `06_extraction_quality_review.ipynb`: review failures, needs-review rows, flattened events, and simple aggregations.

Bengali-first extraction notebooks:

1. `01_load_bengali_articles.ipynb`: load Bengali article CSVs.
2. `02_bengali_cleaning_and_sampling.ipynb`: clean Bengali text and create `bengali_sample_20_articles.csv`.
3. `03_bengali_keyword_prefilter.ipynb`: run Bengali keyword prefiltering.
4. `04_bengali_number_date_location_utils.ipynb`: test Bengali number, date, and location utilities.
5. `05_ollama_bengali_event_extraction.ipynb`: extract one Bengali article with Ollama.
6. `06_validate_bengali_extracted_events.ipynb`: validate Bengali extraction with metric/date context.
7. `07_batch_bengali_extraction_experiment.ipynb`: run Bengali batch extraction and save `bengali_ollama_results.jsonl`.
8. `08_bengali_extraction_quality_review.ipynb`: flatten and review Bengali extraction outputs.

JSONL import notebooks:

1. `01_load_bengali_jsonl_articles.ipynb`: load Bengali JSONL rows, inspect article metadata, normalize fields, and save `sample_20_bengali_articles.jsonl`.
2. `02_compare_csv_jsonl_import.ipynb`: compare CSV and JSONL samples after normalizing to common article columns.

Model input notebooks:

1. `09_filter_numeric_articles_for_models.ipynb`: load CSV/JSONL articles, clean Bengali text, extract explicit numeric mentions, and save only numeric articles to `data/model_inputs/numeric_articles_for_models.jsonl.gz`, plus a CSV preview.
2. `10_mvp_bangla_news_classification_architecture.ipynb`: self-contained MVP architecture for `road_accident`, `crop_production`, and `other`, including numeric relevance validation and Ollama prompt building.

## Experimentation Only

Notebook code is intentionally simple and readable. It is not production worker code.

When notebook logic proves useful, move it into backend services, tests, and migrations as needed. Production extraction must continue to use staging plus validation before promotion to final event tables.

## Model Publish to HuggingFace

Code to publish model using colab VM.

```bash
hf auth token
HF_TOKEN=$(hf auth token) python ml/publishing/publish.py --namespace saidylive --publish
```
