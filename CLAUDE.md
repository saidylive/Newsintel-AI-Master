# NewsIntel AI — Project Briefing

You are working on **NewsIntel AI**, a multilingual news-intelligence monorepo that
extracts structured public-safety events (accidents, disasters, crop reports, crimes)
from Bengali and English Bangladeshi news. Repo root: `/Users/saidy/works/newsintel-ai-master`.

`origin` → `saidylive/Newsintel-AI-Master`. This repo carries the full history of
the original `newsintel-ai`, which remains at `/Users/saidy/works/newsintel-ai`
as the pre-restructure checkout (and holds the real `data/` pipeline state).

**Teacher/student split — the key mental model.** The LLM pipeline
(`newsintel_staging/`) generates silver labels at BUILD time. Five distilled XLM-R
models (`ml/`) serve at RUN time on CPU via ONNX INT8. No LLM runs in production.

## Monorepo layout

```
apps/backend/            FastAPI + SQLAlchemy + Alembic + Celery. Production
                         target. news_events, event_entities, event_evidence
                         tables; Pass-1/Pass-2 LLM clients (Groq, OpenAI,
                         Ollama). Probes at /healthz + /readyz.
                         DO NOT modify unless explicitly asked.
apps/frontend/           Next.js 14 App Router dashboard. TypeScript only —
                         the legacy .jsx and src/newsintel/ trees were deleted
                         in the monorepo restructure.

ml/                      The machine-learning layer.
   models/               The 5 published models: event_detection,
                         event_classification, evidence_selection,
                         named_entity_recognition, relation_extraction.
                         Each has schema.py + README.md.
   training/             One entry point per model. PERCENT-FORMAT notebook
                         sources — they generate notebooks/colab_generic_ie/.
                         `python -m ml.training --model <name>`
   evaluation/           evaluate_all.py harness + dispatcher
   preprocessing/        Dataset construction (NER, RE, evidence, public data)
   inference/            ONNX export, INT8 quantization, KG builder
   publishing/           publish.py (HF bundles) + validate_registry.py
   configs/              One YAML per model — the reproducible training contract
   common/               registry.py (re-export) + config.py (overlay)
   tools/                build_notebooks.py — regenerates the Colab notebooks
   legacy_sklearn/       Superseded TF-IDF baseline. Quarantined, not deleted.

pipelines/               full_pipeline.py + extraction_pipeline.py
                         (also percent-format notebook sources)

newsintel_staging/       The LLM TEACHER pipeline. Pydantic schemas, decoupled
                         LLM layer (no backend imports), pure-Python stages.
   schemas/              CanonicalArticle, Pass1Output, Accident/Disaster/
                         CropReport/CrimeEvent, Incident, PromotionRecord
   llm/                  Pass1Client + Pass2Client + GroqClient + OllamaClient
                         + Pass1FallbackClient + ResponseCache + CostTracker
   pipeline/             ingest, clean, pass1_runner, pass1_review,
                         pass2_runner, verify, location, numbers, cluster,
                         evaluate, promotion, regex_extract, prefilter
   extract/registry.py   MODEL_SPECS — the contract shared by training,
                         publishing, and serving. ml/common/registry.py
                         re-exports it; model_registry.yaml is generated
                         from it and verified by `make registry`.
   kg/                   KG schemas (LLM-teacher taxonomy — NOT the distilled
                         model label sets, which live in ml/preprocessing/)
   geo/                  GeoNames Bangladesh gazetteer (BD.txt bundled, 7 MB)
   tests/                Unit + integration tests

newsintel_serving/       Manifest-driven CPU/ONNX inference. Deliberately
                         torch-free — no dependency on the training stack.
newsintel_nlp/           Older Bangla experiment. Still a live dep of tests/.

infrastructure/docker/   docker-compose.yml (paths are ../../ relative)
scripts/                 run_pass1_pass2_full.py, recover_pass1.py,
                         run_xlmr_prefilter.py, smoke_test_serving.py,
                         run_full_pipeline.py
notebooks/staging/       LLM-teacher driver notebooks (hand-maintained)
notebooks/colab_generic_ie/  GENERATED from ml/ — never hand-edit
docs/                    architecture/, models/, datasets/, deployment/,
                         linkedin/, backend/
data/                    Tracked: README.md, schemas/, samples/ ONLY.
data/staging/            Intermediate parquets. Gitignored.
data/llm_calls/          llm_calls.jsonl — powers the ResponseCache. Gitignored.
```

## The pipeline (notebook order)

```
00  download_kaggle_dataset       Kaggle bd_eng_news_daily.csv → data/kaggle/
01  ingest_normalize              CSV → CanonicalArticle parquet (713,239 rows)
02  clean_dedup                   Whitespace + dedup → 685,214 rows
02b prefilter                     Stage A: keyword + embedding + heuristic UNION
                                  → 46,110 rows (93.3% cut)
03  pass1_classification          LLM: classify into {accident, disaster,
                                  crop_report, crime, none}
04  pass1_review                  Filter no_event → s04_pass1_filtered
05  pass2_accident                LLM: structured AccidentEvent extraction
06  pass2_disaster                Same for DisasterEvent
07  pass2_crop_report             Same for CropReport
07b pass2_crime                   Same for CrimeEvent
08  verification                  Span checks + numeric range sanity
09  location_resolution           GeoNames BD lookup → lat/lon + district
10  number_normalization          Regex normalize + locate in article body
11  clustering                    Group events into Incidents
12  evaluation                    Intrinsic metrics JSON
13  promotion_payload             Backend-importer-ready parquet (PromotionRecord)
99  cost_quality_dashboard        Inline matplotlib charts, read-only
```

## Cost optimization stack (built, all working)

```
Stage A: prefilter         → ~75% volume reduction before any LLM
Stage B: 8b primary + 70b  → cheap default, second-opinion on confidence<0.7
        fallback
Stage C-β: regex hints     → pre-extract counts, merge into Pass-2 output
                             (LLM-set values always win)
Caching (scope 1)          → ResponseCache.from_log(llm_calls.jsonl)
                             skips identical (model, prompt) calls
                             → free re-runs, free recovery

Target: <$1/month for 6,000 Bangladesh news articles. Currently projects
to ~$0.06/month first-run, ~$0 on re-runs.

Deferred:
  Caching scope 2 (semantic dedup before prefilter)
  Stage C-γ (full NER hybrid for Pass-2)
  Phase D (distill DistilBERT classifier, drop Pass-1 LLM entirely)
```

## Critical conventions

1. **Don't touch `apps/backend/app/`** unless explicitly asked. Staging is fully
   decoupled (Q3, Q12 from the Step 2 design). Pass-2 prompts compose raw
   provider SDKs directly, no backend imports.

2. **NEVER delete files under `data/staging/` or `data/llm_calls/`** unless
   the user explicitly asks. They contain user-generated pipeline state,
   including LLM responses that took hours to produce. (Lesson learned the
   hard way — deleted a 605-row Pass-1 result that had to be regenerated.)

3. **No git commits without explicit user request.** Stage changes, but wait
   for "commit this" before running `git commit`.

4. **No code without explicit permission when discussing.** If you're in a
   design discussion, propose options and wait for direction before writing code.

5. **LLM cost rules:**
   - Local Ollama calls are OK (free).
   - Paid LLMs (Groq, OpenAI, Anthropic) — NEVER run without explicit user
     permission for each invocation. Cite cost estimates before asking.

6. **Don't delete the dryrun parquets** in `data/staging/*_dryrun.parquet` —
   they're inspection artifacts.

7. **When patching notebooks**, use a Python script that loads the JSON,
   modifies cells, and re-writes — not NotebookEdit (the JSON files often
   have cells that pre-date proper IDs). Numpy-truthy on parquet list columns
   is a recurring bug class — always use `len(x) == 0` not `if not x:`.

## Numbers you should know

```
685,214     Cleaned articles in s02_cleaned_articles.parquet
46,110      Prefilter survivors (cosine 0.6 en / 0.72 bn)
34.1%       Pass-1 no-event rate over the 10,938 classified so far
8,935       Verified events; 8,351 incidents after clustering
$0.36       Total LLM teacher cost, 26,857 calls
751         Recovered Pass-1 labels (the ground-truth-ish training set)
~48         True positives in the 751 (the actual events)
367+        Unit tests, all green
$0.06/mo    Projected cost at 6k articles/month, Groq 8b + fallback
```

## How to run things

```bash
cd /Users/saidy/works/newsintel-ai-master

# Activate the env (apps/backend/.venv is the canonical venv)
source apps/backend/.venv/bin/activate

# Run all tests
make test        # or: pytest tests newsintel_staging/tests newsintel_serving/tests -q
                 #     cd apps/backend && pytest tests -q

# Run a notebook
jupyter notebook notebooks/staging/03_pass1_classification.ipynb

# Run the full Pass-1+Pass-2 driver against local Ollama (resumable)
STAGING_PASS1_MODEL=qwen2.5:7b-instruct \
STAGING_PASS2_MODEL=qwen2.5:7b-instruct \
python scripts/run_pass1_pass2_full.py

# Tail progress
tail -f data/llm_calls/run_full.log
watch -n 5 'cat data/llm_calls/run_full.progress'
```

## Environment variables (root `.env`; `apps/backend/.env` still honoured)

```
GROQ_API_KEY=gsk_...           # user has a real key here
STAGING_PASS1_PROVIDER=groq|ollama   # default groq
STAGING_PASS1_MODEL=llama-3.1-8b-instant  (groq) or qwen2.5:7b-instruct (ollama)
STAGING_PASS1_FALLBACK_MODEL=llama-3.3-70b-versatile  # optional, enables fallback
STAGING_PASS1_FALLBACK_THRESHOLD=0.7
STAGING_PASS2_PROVIDER=...     # same set, defaults to STAGING_PASS1_PROVIDER
STAGING_PASS2_MODEL=...
OLLAMA_HOST=http://localhost:11434
```

## Current state (as of this briefing)

- All 15 staging notebooks built; 1-11 executable.
- Optimization stack (Stages A + B + C-β + caching) complete with tests.
- **The LLM-teacher run is complete.** All 13 stages have output in
  `data/staging/`, through `13_promotion_payload.parquet` (8,351 incidents).
  The funnel matches "Numbers you should know" above; `12_evaluation_metrics.json`
  is computed. Re-runs are free — `data/llm_calls/llm_calls.jsonl` holds the
  26,855-entry ResponseCache.
- The pipeline runs on Colab against Google Drive (`MyDrive/newsintel-ai`), not
  locally — see `notebooks/colab/` for the Pass-1/Pass-2 drivers (OpenRouter,
  Ollama and vLLM variants). Drive is the source of truth for `data/`.
- The promotion payload is imported into Postgres: 8,351 `news_events`,
  5,266 `event_entities`, 18,180 `event_evidence`. `make bootstrap` brings up
  the stack and migrates a fresh volume; `make import-events` loads the payload.
- `data/distill/` holds the 5 trained XLM-R students (FP32 torch) plus the
  sklearn baselines. They have not been re-exported to ONNX INT8 yet.
- `scripts/run_pass1_pass2_full.py` remains the resumable driver. Running it
  again skips already-classified articles (parquet-level resume) AND skips
  identical prompts (cache-level skip).

## Open work / natural next steps

1. **ONNX INT8 re-export** of the recovered `data/distill/` XLM-R checkpoints,
   to regenerate the published `ml/models/` bundles. Three of the five
   (relevance, eventtype, evidence) have no `metrics.json` and are unevaluated.
2. **Import the member article bodies** — `make import-articles` has not been
   run, so only incidents are in Postgres, not the article text.
3. **Daily cron** to process new articles automatically (free thanks to cache).
4. **Distillation (Phase D)** to drop Pass-1 LLM cost to zero. The training
   sets already exist in `data/generic/processed/` (NER / RE / evidence).
5. **Semantic dedup before prefilter** — another ~5-15% volume reduction.
6. **Relation-triple KG edges** — import the RE output so `/kg` can serve real
   triples instead of co-occurrence (see docs/architecture/application.md).

Done: the full teacher run, the backend importer ("Q9 graduation"), and the
knowledge-graph endpoint + dashboard view.

## When responding

- Be terse. The user prefers brief execution updates over verbose plans.
- Ask before substantial new directions, especially anything with cost.
- Default to making the call on minor decisions (threshold tweaks,
  filename choices). The user will redirect if needed.
- Match the existing module style (`@dataclass(slots=True, frozen=True)` for
  reports, Pydantic for schemas, structlog-style "verb, what, with-what" log
  messages, comma-separated counts in print output).
- Track work with TaskCreate only if the turn involves multiple distinct
  steps you might lose track of — not for single-deliverable turns.
