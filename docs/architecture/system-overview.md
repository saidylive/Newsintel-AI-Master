# System overview

NewsIntel AI turns Bengali and English news articles into structured,
citable public-safety event records. It is one system with three layers: an
application layer users interact with, an ML layer of five independently
published models, and a data layer that stores what the pipeline produced.

Components marked **planned** do not exist yet. Everything else is implemented
in this repository.

## The whole system

```mermaid
flowchart TB
    subgraph sources["Sources"]
        kaggle["Kaggle BD news corpus<br/>CSV / JSONL"]
        rss["RSS ingestion<br/>(planned)"]
    end

    subgraph ingest["Ingestion and preparation"]
        norm["Normalise → CanonicalArticle"]
        clean["Clean + deduplicate"]
        prefilter["Keyword / embedding prefilter"]
    end

    subgraph models["Five published models — ONNX INT8, CPU, LLM-free"]
        m1["1 · Event Detector<br/>newsintel-relevance"]
        m2["2 · Event Classifier<br/>newsintel-event-type"]
        m3["3 · Evidence Selector<br/>newsintel-evidence"]
        m4["4 · Multilingual NER<br/>newsintel-ner"]
        m5["5 · Relation Extractor<br/>newsintel-re"]
    end

    subgraph assemble["Assembly"]
        kg["Knowledge graph<br/>entity linking + triples"]
        geo["Location resolution<br/>GeoNames BD gazetteer"]
        numbers["Number normalisation"]
        json["Structured event record"]
    end

    subgraph store["Storage"]
        pg[("PostgreSQL<br/>articles, events,<br/>entities, evidence")]
        ch[("ClickHouse<br/>analytics — optional")]
        redis[("Redis<br/>Celery broker")]
    end

    subgraph app["Application"]
        api["FastAPI<br/>apps/backend"]
        celery["Celery workers"]
        ui["Next.js dashboard<br/>apps/frontend"]
    end

    subgraph release["Release"]
        hf["Hugging Face<br/>5 model repositories"]
        reg["model_registry.yaml<br/>+ ml/common/registry.py"]
    end

    kaggle --> norm
    rss -.-> norm
    norm --> clean --> prefilter --> m1
    m1 -->|relevant| m2 --> m3 --> m4 --> m5
    m5 --> kg
    m4 --> geo
    m4 --> numbers
    kg --> json
    geo --> json
    numbers --> json
    json --> pg
    pg --> api
    pg --> ch
    api <--> celery
    celery <--> redis
    api --> ui
    reg --> hf
    hf -.->|"manifest-driven download"| models

    classDef planned stroke-dasharray: 5 5
    class rss planned
```

## Layers

### Application layer — `apps/`

| | |
|---|---|
| **Frontend** | Next.js 14 (App Router), React 18, Tailwind, ApexCharts/Recharts. Dashboards for accidents, disasters, crime, and crops; article and event detail views with evidence display; pipeline audit views. TypeScript only. |
| **Backend** | FastAPI + SQLAlchemy + Alembic. Eight routers: articles, extraction, events, analytics, staging, audit, pipeline, ml. Celery workers for long-running jobs. |

The backend calls reusable pipeline and inference components; it does not
contain training code.

### ML layer — `ml/`, `newsintel_serving/`

Five XLM-R models, each fine-tuned for one stage, exported to ONNX INT8, and
published to its own Hugging Face repository. Serving loads a bundle by its
`model_manifest.json` and is deliberately torch-free — the inference path has
no dependency on the training stack.

See [ml-pipeline.md](ml-pipeline.md) for how the five models compose, and
[application.md](application.md) for the request path.

### Data layer

PostgreSQL is the system of record. ClickHouse is optional and used only for
analytical queries. Redis backs Celery. The knowledge graph is currently
materialised as triples alongside the relational store rather than in a
dedicated graph database.

## Two extraction paths, one output schema

This is the design decision that shapes everything else.

```mermaid
flowchart LR
    doc["Article"]

    subgraph teacher["Teacher path — build-time only"]
        llm1["Pass 1 · LLM classification"]
        llm2["Pass 2 · LLM structured extraction"]
    end

    subgraph student["Student path — production"]
        s1["Five distilled models"]
    end

    silver[("Silver labels<br/>data/staging/*.parquet")]
    out["Structured event record"]

    doc --> llm1 --> llm2 --> silver
    silver -->|"training data"| s1
    doc --> s1 --> out

    style teacher stroke-dasharray: 5 5
```

The LLM path (`newsintel_staging/`, Groq / OpenAI / Ollama) generated the
training data. It is **not** in the production inference path. Production
inference runs the five distilled models on CPU at no per-document API cost.

Consequences worth stating plainly:

- Model quality is bounded by the teacher's accuracy, which was measurably
  worse on Bengali than English.
- Marginal cost per document is compute only — no token billing, no rate limit,
  no third-party availability dependency.
- The teacher path is still maintained, because retraining needs fresh silver
  labels.

## Repository boundaries

| Directory | Owns | Must not contain |
|---|---|---|
| `apps/frontend/` | User-facing UI, API integration | Model code, credentials |
| `apps/backend/` | API, auth, DB, jobs, serving integration | Training pipelines |
| `ml/` | Preprocessing, training, evaluation, publishing | Web concerns |
| `newsintel_serving/` | Manifest-driven CPU inference | torch, training code |
| `newsintel_staging/` | LLM teacher pipeline, registry, KG schemas | Backend imports |
| `pipelines/` | Stage orchestration | Model internals |
| `data/` | Schemas, samples, documentation | Corpora, weights, PII |

`newsintel_staging` is deliberately decoupled from `apps/backend`: it composes
provider SDKs directly and imports nothing from the web application, so the
teacher pipeline can run in Colab or on a laptop with no database.

## Where things are published

The GitHub repository is the authoritative engineering codebase. The five
Hugging Face repositories are the authoritative release locations for weights,
tokenizers, label maps, thresholds, and model cards. No weights are tracked in
git.

`ml/common/registry.py` is the machine-readable contract shared by training,
publishing, and serving; `model_registry.yaml` is generated from it and checked
in CI. See [../models/model-release-process.md](../models/model-release-process.md).
