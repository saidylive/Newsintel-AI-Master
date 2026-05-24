# NewsIntel AI — Project Briefing

You are working on **NewsIntel AI**, a backend-first pipeline that extracts structured public-safety events (accidents, disasters, crop reports, crimes) from English Bangladeshi news articles. Repo root: `/Users/saidy/works/newsintel-ai`.

## Three packages — three concerns

```
backend/                 FastAPI + SQLAlchemy + Alembic. Production target.
                         Has news_events, event_entities, event_evidence tables
                         and Pass-1/Pass-2 LLM clients (Groq, OpenAI, Ollama).
                         DO NOT modify unless explicitly asked.

newsintel_nlp/           Older Bangla-focused experiment (transformers + sklearn,
                         dataclass-based schemas). Treat as reference, not a dep.

newsintel_staging/       The active pipeline. Pydantic schemas, decoupled LLM
                         layer (no backend imports), pure-Python pipeline stages.
   schemas/              CanonicalArticle, Pass1Output, Accident/Disaster/
                         CropReport/CrimeEvent, Incident, PromotionRecord
   llm/                  Pass1Client + Pass2Client + GroqClient + OllamaClient
                         + Pass1FallbackClient + ResponseCache + CostTracker
   pipeline/             ingest, clean, pass1_runner, pass1_review,
                         pass2_runner, verify, location, numbers, cluster,
                         evaluate, promotion, regex_extract, prefilter
   geo/                  GeoNames Bangladesh gazetteer (BD.txt bundled, 7 MB)
   tests/                367+ unit + integration tests, all green

notebooks/staging/       15 numbered notebooks (00→13 + 99). Driver layer —
                         thin cells call into newsintel_staging.*. Each has a
                         standard 7-section template: Purpose, Setup, Inputs,
                         Outputs, Work, Sanity checks, Inspection.

scripts/                 run_pass1_pass2_full.py, recover_pass1.py
                         (resumable Ollama drivers for the staging pipeline)

data/staging/            All intermediate parquets land here. Gitignored.
data/llm_calls/          llm_calls.jsonl — append-only log of every LLM call
                         with response_content (powers the ResponseCache).
                         Gitignored.
```

## The pipeline (notebook order)

```
00  download_kaggle_dataset       Kaggle bd_eng_news_daily.csv → data/kaggle/
01  ingest_normalize              CSV → CanonicalArticle parquet (13,674 rows)
02  clean_dedup                   Whitespace + dedup → 9,916 rows (24% drop)
02b prefilter                     Stage A: keyword + embedding + heuristic UNION
                                  → 1,741 rows (75-82% cut, ≥95% true recall)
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

1. **Don't touch `backend/app/`** unless explicitly asked. Staging is fully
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
9,916       Cleaned articles in s02_cleaned_articles.parquet
1,741       Prefilter survivors at cosine threshold 0.45
~6%         Real positive rate from Pass-1 (post-strict-prompts)
751         Recovered Pass-1 labels (the ground-truth-ish training set)
~48         True positives in the 751 (the actual events)
367+        Unit tests, all green
$0.06/mo    Projected cost at 6k articles/month, Groq 8b + fallback
```

## How to run things

```bash
cd /Users/saidy/works/newsintel-ai

# Activate the env (backend/.venv is the canonical venv)
source backend/.venv/bin/activate

# Run all tests
pytest backend/tests tests newsintel_staging/tests -q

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

## Environment variables (all in `backend/.env`)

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

- All 15 staging notebooks built; 1-11 executable. 12/13/99 need full chain
  to be run to be meaningful.
- Optimization stack (Stages A + B + C-β + caching) complete with tests.
- Pass-1 partially run: 418 / 1,741 prefiltered articles classified
  (s03_pass1_results.parquet has 1,051 rows total including 633 from earlier
  non-prefilter runs).
- Pass-2 has only ~26 articles processed across the 4 types
  (s05/s06/s07/s07b parquets).
- `scripts/run_pass1_pass2_full.py` is the resumable driver to finish both.
  Running it again skips already-classified articles (parquet-level resume)
  AND skips identical prompts (cache-level skip).

## Open work / natural next steps

1. **Finish the in-flight full run** (~2 h Ollama, free) — gives you a
   complete pipeline state to feed notebook 12/13/99.
2. **Backend importer** that consumes s13_promotion_payload.parquet and
   writes extracted_event_staging + news_events rows. ~half day. The "Q9
   graduation" path.
3. **Daily cron** to process new articles automatically (free thanks to cache).
4. **Distillation (Phase D)** to drop Pass-1 LLM cost to zero. ~1 day setup;
   needs ~1,000+ clean labels.
5. **Semantic dedup before prefilter** — another ~5-15% volume reduction.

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
