<div align="center">

# NewsIntel AI

**Turning Bengali and English news into structured, citable public-safety intelligence.**

One pipeline, five independently published models, and a working web
application — from a raw article to an event record you can trace back to the
sentence it came from.

[![Code license](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Model license](https://img.shields.io/badge/models-CC--BY--NC--4.0-lightgrey)](LICENSE-MODELS)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![Next.js](https://img.shields.io/badge/next.js-14-black)](apps/frontend)
[![Tests](https://img.shields.io/badge/tests-465%20passing-brightgreen)](#testing)

</div>

![NewsIntel AI — Global Intelligence Dashboard](docs/screens/overview.png)

---

## The problem

Thousands of Bangladeshi news articles are published every day. Buried in them
is data nobody can query: how many road accidents happened in Cox's Bazar last
month, which districts flooded during the monsoon, how much of the aman harvest
was lost.

That information exists only as prose. You cannot filter it, chart it, or join
it to anything else.

NewsIntel AI reads those articles and produces a structured event record — type,
location, casualty counts, entities, relations — **with the source sentence
attached to every extracted field**, so a person can verify a number instead of
trusting it.

## What you see

A dashboard of extracted events by type, district, and date. Open an event and
you get its entities, its relations, and the sentences the model used as
evidence. Nothing is a black box: every field points back at the text it came
from.

### Extraction you can audit

The differentiating view: a structured event beside its **original Bengali
article, with the exact evidence sentences the model used highlighted inline.**
You verify a number instead of trusting it.

![Event detail with Bengali evidence highlighting](docs/screens/evidence-view.png)

### The rest of the product

<table>
<tr>
<td width="50%"><img alt="Model Evaluation — test-set metrics for all five models" src="docs/screens/model-evaluation.png"></td>
<td width="50%"><img alt="Model Registry — the five published Hugging Face models" src="docs/screens/model-registry.png"></td>
</tr>
<tr>
<td align="center"><b>Model Evaluation</b> — real test metrics, per-label breakdowns, silver-label provenance stated on the page</td>
<td align="center"><b>Model Registry</b> — the five published models, release metadata and taxonomy, generated from <code>model_registry.yaml</code></td>
</tr>
</table>

## Why it is technically interesting

**An LLM built the training data. No LLM runs in production.**

A large model generated silver labels once. Five small XLM-R models were
distilled from those labels, quantized to INT8 ONNX, and now run on CPU — no
per-document API cost, no rate limit, no third-party availability dependency.

The five stages are separate models on purpose: different granularities
(document, sentence, token, entity pair), independent operating thresholds,
independent release cadence, and failures you can attribute to a specific stage.
A registry contract binds training, publishing, and serving together so they
cannot silently drift apart.

## Links

| | |
|---|---|
| **Live demo** | Not publicly deployed yet — run it locally (see [Quick start](#quick-start)) |
| **Documentation** | [docs/](docs/) · [architecture](docs/architecture/system-overview.md) · [ML pipeline](docs/architecture/ml-pipeline.md) |
| **Hugging Face models** | [the five models](#the-five-models) |
| **Dataset** | Not published — see [data governance](docs/datasets/data-governance.md) |
| **Article series** | LinkedIn technical series — [Part 1](https://www.linkedin.com/posts/sheikh-saidy_machinelearning-nlp-multilingualai-activity-7486110611794182144-_Rwn) · [Part 2](https://www.linkedin.com/posts/sheikh-saidy_machinelearning-nlp-mlops-activity-7487415645677125632-y5VH) · [Part 3](https://lnkd.in/p/gwx4uZXW) |

## Key capabilities

- Ingest and normalise Bengali and English news from CSV and JSONL
- Deduplicate near-identical wire copy before it can leak across data splits
- Detect whether an article reports a real public-safety event
- Classify the event type — multi-label, because reality overlaps
- Select the sentences that support each extracted field
- Extract 11 entity types and 19 relation types across both languages
- Resolve locations against a bundled GeoNames Bangladesh gazetteer
- Normalise Bengali numerals, dates, and units
- Cluster related reports into single incidents
- Serve analytics by date, district, and event type
- Publish every model to Hugging Face as a self-describing bundle

## Architecture

```mermaid
flowchart LR
    subgraph ingest["Ingest"]
        A["News<br/>CSV / JSONL"] --> B["Clean +<br/>deduplicate"]
    end

    subgraph models["Five models — CPU, ONNX INT8, LLM-free"]
        C["1 · Detect"] --> D["2 · Classify"] --> E["3 · Evidence"] --> F["4 · NER"] --> G["5 · Relations"]
    end

    subgraph assemble["Assemble"]
        H["Knowledge graph<br/>+ geo + numbers"]
    end

    subgraph app["Application"]
        I[("PostgreSQL")] --> J["FastAPI"] --> K["Next.js"]
    end

    B --> C
    G --> H --> I
    HF["Hugging Face<br/>5 repositories"] -.->|"manifest-driven"| models
```

Full diagrams: [system overview](docs/architecture/system-overview.md) ·
[ML pipeline](docs/architecture/ml-pipeline.md) ·
[application](docs/architecture/application.md)

## The five models

| Component | Purpose | Languages | Metric (silver test set) | Hugging Face |
|---|---|---|---:|---|
| **Event Detector** | Detect event-bearing content | BN, EN | **F1 0.92** · P 0.88 / R 0.96 | [`newsintel-relevance`](https://huggingface.co/saidylive/newsintel-relevance) |
| **Event Classifier** | Classify event types (multi-label) | BN, EN | **macro-F1 0.88** · micro 0.90 | [`newsintel-event-type`](https://huggingface.co/saidylive/newsintel-event-type) |
| **Evidence Selector** | Select supporting sentences | BN, EN | **R@1 0.81** (domain) · 0.89 blended | [`newsintel-evidence`](https://huggingface.co/saidylive/newsintel-evidence) |
| **Multilingual NER** | Extract 11 entity types (23 BIO tags) | BN, EN | **entity-F1 0.84** · P 0.83 / R 0.86 | [`newsintel-ner`](https://huggingface.co/saidylive/newsintel-ner) |
| **Relation Extractor** | Extract 19 relation types | BN, EN | **macro-F1 0.78** · acc 0.94 | [`newsintel-re`](https://huggingface.co/saidylive/newsintel-re) |

All five published 2026-07-20 as ONNX INT8, `xlm-roberta-base` fine-tunes.

**These are silver-label metrics** — measured against the LLM teacher's labels,
not human gold. Read them as *agreement with the teacher*, and see the two
caveats that matter most: the evidence selector's blended R@1 (0.89) is lifted
by public benchmark data, so the **domain** figure (0.81, and bn-F1 0.59) is the
honest one; and the end-to-end pipeline is far weaker than any single stage
(field exact-match **0.13**), because stage errors compound. Full breakdown,
per-label and per-language, in
[docs/models/evaluation-status.md](docs/models/evaluation-status.md).

The detector's decision threshold is `p ≥ 0.098`, well below 0.5 on purpose: the
gate is tuned for recall (floor 0.97), because a document dropped there is
invisible to every stage after it.

Per-model documentation lives in
[`ml/models/<name>/README.md`](ml/models/); the machine-readable index is
[`model_registry.yaml`](model_registry.yaml), generated from
[`ml/common/registry.py`](ml/common/registry.py) and verified by `make registry`.

Every bundle is **self-describing**: a `model_manifest.json` carries the task,
labels, thresholds, max length, and the exact decision rule, so a serving
process uses the model without importing any training code.

## End-to-end pipeline

```text
News ingestion
  → Cleaning and deduplication
  → Event detection             ← model 1, recall-first gate
  → Event-type classification   ← model 2, multi-label router
  → Evidence sentence selection ← model 3, target-conditioned ranking
  → Named entity recognition    ← model 4, 11 types, BN + EN
  → Relation extraction         ← model 5, 19 types
  → Knowledge graph
  → Search, analytics, and structured event records
```

Volume through the funnel, from the most recent full run
(`data/staging/12_evaluation_metrics.json`):

| Stage | Rows |
|---|---:|
| Canonical articles ingested | 713,239 |
| After cleaning and deduplication | 685,214 |
| After prefiltering (keyword ∪ embedding ∪ heuristic) | 46,110 |
| Classified by the LLM teacher so far | 10,938 |
| Judged event-bearing | 7,210 (65.9%) |
| Structured events extracted | 9,197 |
| Passed verification | 8,935 (97.2% span-resolution rate) |
| Clustered into incidents | 8,351 |

The teacher pass has covered 10,938 of the 46,110 prefilter survivors — it is
resumable and still incomplete. Total LLM teacher cost to date: **$0.36** across
26,857 calls, the large majority run locally on Ollama at zero cost.

## Evaluation summary

Per-model test-set metrics (silver labels):

| Model | Headline | Detail |
|---|---:|---|
| Event Detector | F1 **0.92** | P 0.88 / R 0.96 · ROC-AUC 0.96 · PR-AUC 0.98 |
| Event Classifier | macro-F1 **0.88** | micro-F1 0.90 · is-event F1 0.93 |
| Evidence Selector | R@1 **0.81** domain | R@1 0.89 blended · MRR 0.94 · bn-F1 0.59 |
| Multilingual NER | entity-F1 **0.84** | P 0.83 / R 0.86 · token-acc 0.94 |
| Relation Extractor | macro-F1 **0.78** | accuracy 0.94 |

The per-label and per-language breakdowns, the two superseded model lineages,
and the sobering **end-to-end** numbers (field exact-match **0.13** once stage
errors compound) are in
[**docs/models/evaluation-status.md**](docs/models/evaluation-status.md).

Pipeline-level metrics from a real run:

| | |
|---|---:|
| Span-resolution rate | 97.2% |
| Location resolution (of attempted) | 87.0% |
| Numbers located back in article body | 2.0% — a known weakness |
| LLM teacher cost, 26,857 calls | $0.36 |

**Read this before citing any number from this project.** Training labels are
**silver, not gold** — generated by an LLM teacher, not by human annotators.
Every model metric therefore measures *agreement with the teacher*, not accuracy
against ground truth, and Bengali performance is bounded below English at every
stage because the teacher was weaker on Bengali. A human-annotated gold
test set is the single highest-value improvement available.

## Quick start

```bash
git clone https://github.com/saidylive/Newsintel-AI-Master.git
cd Newsintel-AI-Master
cp .env.example .env          # then fill it in
make setup                    # Python env + backend/ML deps + npm install
make test                     # 465 tests
```

Then either bring up the whole stack:

```bash
make up                       # PostgreSQL, Redis, backend, Celery, frontend
```

or run the two servers directly:

```bash
make backend                  # FastAPI on :8000
make frontend                 # Next.js on :3000
```

Verify with `curl localhost:8000/healthz`.

Requires Python ≥ 3.11 and Node ≥ 18. `make help` lists every target.

## Frontend development

```bash
cd apps/frontend
npm install
npm run dev                   # :3000
npm run build
npm run lint
```

Next.js 14 App Router, React 18, TypeScript, Tailwind, ApexCharts + Recharts.
`@/*` maps to `./src/*`. Routes under `app/` are thin shells around views in
`src/views/`. TypeScript only — no `.jsx` files.

## Backend development

```bash
cd apps/backend
source .venv/bin/activate
uvicorn app.main:app --reload         # :8000, interactive docs at /docs
alembic upgrade head                  # migrations
pytest tests -q
```

FastAPI + SQLAlchemy + Alembic + Celery, with probes at `/healthz` (liveness,
touches no dependency) and `/readyz` (readiness, checks PostgreSQL).

Day-to-day operations — importing articles, running extraction jobs, choosing an
LLM provider, analytics — are in
[docs/backend/operations.md](docs/backend/operations.md).

### Authentication and the admin panel

Operator accounts authenticate with JWT (argon2id password hashing). **Write
endpoints require an admin; public reads and the health probes stay open**, so
the dashboard and demo work without a login. On first startup an admin is seeded
from `INITIAL_ADMIN_*` when the users table is empty.

- `POST /auth/login` → `{access_token, refresh_token}`; send `Authorization:
  Bearer <token>`. `/auth/refresh`, `/auth/me`, `/auth/change-password`.
- `/admin/users` — manage operator accounts. `/admin/config` — a curated set of
  runtime settings (LLM provider/model, thresholds, analytics backend) that
  override the env defaults **without a redeploy**. Secrets stay in the
  environment and are never editable through the UI.
- The frontend has a sign-in page and an `/admin` panel (users + configuration),
  gated to admins.

> The default `JWT_SECRET` in `.env.example` is for local dev only. Set a strong
> one (`openssl rand -hex 32`) and put the API behind TLS before exposing it —
> see [SECURITY.md](SECURITY.md).

## Training

```bash
make train MODEL=event_detection
# or
python -m ml.training --model event_detection --config ml/configs/event_detection.yaml
python -m ml.training --list
```

| Model | Entry point | Config |
|---|---|---|
| Event Detector | `ml/training/train_event_detector.py` | `ml/configs/event_detection.yaml` |
| Event Classifier | `ml/training/train_event_classifier.py` | `ml/configs/event_classification.yaml` |
| Evidence Selector | `ml/training/train_evidence_selector.py` | `ml/configs/evidence_selection.yaml` |
| Multilingual NER | `ml/training/train_ner.py` | `ml/configs/named_entity_recognition.yaml` |
| Relation Extractor | `ml/training/train_relation_extractor.py` | `ml/configs/relation_extraction.yaml` |

Hyper-parameters resolve in this order: in-file default → `ml/configs/<model>.yaml`
→ `NEWSINTEL_<MODEL>_<KEY>` environment variable. No absolute paths, device IDs,
dataset locations, or tokens are hard-coded.

The training modules are percent-format: they run as scripts **and** generate the
Colab notebooks in `notebooks/colab_generic_ie/`. The modules are the source of
truth — run `make notebooks` to regenerate rather than editing a `.ipynb`.

GPU (Colab T4/L4/A100) for training; CPU for everything else.

## Evaluation

```bash
make evaluate MODEL=named_entity_recognition
python -m ml.evaluation --all
python -m ml.evaluation --list       # which metrics file each model must write
```

Each model writes the metrics file its `ModelSpec` declares, into
`reports/generic/`. The publisher embeds that file into the Hugging Face model
card, so the filename is part of the release contract.

## Hugging Face publishing

```bash
make publish MODEL=event_detection DRY_RUN=1     # dry run — the default
make publish MODEL=event_detection DRY_RUN=0     # actually upload
python -m ml.publishing --list
```

Dry run validates artifacts, writes manifests and model cards locally, prints the
full plan, uploads nothing, and reports which source the Hugging Face token came
from. Repositories are private unless `--public` is passed explicitly.

```bash
make registry          # verify model_registry.yaml matches the code registry
make registry-write    # regenerate it
```

Weights live in Hugging Face; code lives here. There are **not** five GitHub
repositories, and training code is never copied into a model repository — each
model card links back to the training script, evaluation script, and config in
this repository.

Full process: [docs/models/model-release-process.md](docs/models/model-release-process.md)

## Repository structure

```text
apps/
  backend/            FastAPI + SQLAlchemy + Alembic + Celery
  frontend/           Next.js 14 App Router dashboard

ml/
  models/             per-model schemas + documentation (5 packages)
  training/           one entry point per model
  evaluation/         evaluation harness + dispatcher
  preprocessing/      dataset construction from silver labels + public corpora
  inference/          ONNX export, quantization, KG building
  publishing/         Hugging Face bundles + registry validation
  configs/            one YAML per model
  common/             registry contract + configuration overlay
  tools/              Colab notebook generation
  legacy_sklearn/     superseded TF-IDF baseline, kept for provenance

pipelines/            end-to-end orchestration
newsintel_staging/    LLM teacher pipeline, model registry, KG schemas
newsintel_serving/    manifest-driven CPU inference (deliberately torch-free)
newsintel_nlp/        Bangla preprocessing utilities

infrastructure/       Docker Compose and setup scripts
scripts/              resumable pipeline drivers and smoke tests
notebooks/            Colab (generated) and exploratory notebooks
data/                 schemas + synthetic samples only — no corpus
docs/                 architecture, models, datasets, deployment, LinkedIn
tests/                NLP unit tests
model_registry.yaml   the five models, generated from ml/common/registry.py
```

## Testing

```bash
make test              # 465 tests
make lint
```

| Suite | Tests |
|---|---|
| `newsintel_staging/tests` + `newsintel_serving/tests` + `tests` | 393 |
| `apps/backend/tests` | 72 |

Coverage includes schema validation, CSV and JSONL import, Bengali utilities,
keyword prefiltering, every LLM client (fake / OpenAI / Ollama / Groq), the
extraction job flow, event promotion, analytics, ClickHouse sync, the model
registry, response caching, and the ONNX serving path.

## Deployment

```bash
make up
```

See [docs/deployment/deployment-guide.md](docs/deployment/deployment-guide.md).
The shipped configuration is for local development and must not be exposed
publicly as-is.

## Data and licensing

This repository is **dual-licensed**:

| What | License | File |
|---|---|---|
| Source code | **Apache-2.0** | [LICENSE](LICENSE) |
| Model weights, ONNX bundles, derived data | **CC BY-NC 4.0** | [LICENSE-MODELS](LICENSE-MODELS) |

The pipeline code is free to use commercially; the published models remain
non-commercial. That split reflects provenance — the code is original work, but
the models are trained on copyrighted news text with LLM-distilled labels.

Third party: base model XLM-RoBERTa-base (MIT); gazetteer derived from GeoNames
(CC BY 4.0); training corpus of Bangladeshi news from Kaggle (publisher
copyright, **not redistributed**).

No article text, LLM call log, or pipeline state is tracked in git. `data/`
contains only schemas and synthetic samples. Provenance, personal-information
handling, bias, splits, and reproduction instructions:
[docs/datasets/data-governance.md](docs/datasets/data-governance.md).

## Limitations and responsible use

- **Silver labels, no gold test set.** Metrics measure agreement with an LLM
  teacher, not ground truth.
- **Bengali underperforms English** at every stage — inherited from the teacher
  and from English-heavy public corpora.
- **Region- and domain-bound** to Bangladeshi public-safety reporting. Transfer
  elsewhere is unvalidated.
- **Reporting bias is not corrected.** Unreported events are absent; coverage
  skews urban and toward higher casualty counts. Output is **not** an incidence
  rate and must not be presented as one.
- **Allegations are not findings.** `CRIME_TYPE` and `ARRESTED_BY` reflect what
  an article reported, not a legal outcome. Do not build anything that implies
  otherwise about a named individual.
- **No cross-sentence relations and no coreference resolution.**
- **No rate limiting yet.** Auth protects writes, but the API is not throttled;
  put it behind a reverse proxy that rate-limits before public exposure.
- Extracted `PERSON` entities must not be aggregated into profiles of
  individuals.

## Roadmap

- [ ] **Human-annotated gold test set** — the highest-value work available
- [x] Populate per-model metrics from the real evaluation runs
- [ ] Re-publish the Hugging Face bundles so the model cards carry the metrics
      (the manifests still read `"metrics": {}` from the 2026-07-20 release)
- [x] Authentication + admin panel (users and runtime config)
- [ ] Rate limiting on the API
- [ ] Live public demo
- [ ] Knowledge-graph visualisation in the frontend
- [ ] RAG / copilot layer over the extracted records
- [ ] Daily ingestion cron
- [x] CI on every push — ruff lint, model-registry validation, the Python test suites (ML, staging, serving, backend), frontend lint + build, and a repository-safety scan (no secrets, weights, or corpora tracked)

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SECURITY.md](SECURITY.md)

## Citation

```bibtex
@software{saidy_newsintel_ai,
  author = {Md. Sheikh Saidy},
  title  = {NewsIntel AI: A multilingual news-intelligence platform for
            structured public-safety event extraction},
  year   = {2026},
  url    = {https://github.com/saidylive/Newsintel-AI-Master}
}
```

## License

Code is [Apache 2.0](LICENSE); model artifacts are [CC BY-NC 4.0](LICENSE-MODELS).
The source news corpus is covered by neither and is not redistributed.
