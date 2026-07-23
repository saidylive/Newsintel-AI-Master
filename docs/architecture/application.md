# Application architecture

The request path through `apps/backend` and `apps/frontend`.

## Request flow

```mermaid
flowchart LR
    user["Browser"] --> next["Next.js 14<br/>App Router"]
    next -->|"fetch /events, /analytics"| api["FastAPI"]

    subgraph backend["apps/backend"]
        api --> deps["deps.py<br/>session + validation"]
        deps --> svc["services/"]
        svc --> orm["SQLAlchemy models"]
    end

    orm --> pg[("PostgreSQL")]
    svc -->|"long jobs"| queue[["Celery → Redis"]]
    queue --> worker["Worker<br/>extraction + promotion"]
    worker --> pg
    svc -.->|"optional"| ch[("ClickHouse")]
    svc -.->|"inference"| serve["newsintel_serving<br/>ONNX bundles"]
```

## Backend

`apps/backend/app/`

| Package | Responsibility |
|---|---|
| `api/` | Routers, request/response wiring, HTTP status mapping |
| `schemas/` | Pydantic request/response models — the API contract |
| `models/` | SQLAlchemy ORM models |
| `db/` | Session and declarative base |
| `services/` | Business logic: import, extraction, promotion, analytics, Bengali utilities, location normalisation |
| `workers/` | Celery app and tasks |
| `core/` | Settings via `pydantic-settings` |

### Routes

| Prefix | Purpose |
|---|---|
| `/healthz`, `/readyz` | Liveness and readiness probes |
| `/articles` | Import (CSV, JSONL), list, detail, sources |
| `/extraction` | Create and inspect extraction jobs |
| `/events` | Promoted events, list and detail |
| `/analytics` | Aggregates by date, district, event type; ClickHouse sync |
| `/staging` | Staging-pipeline state |
| `/audit` | Pipeline audit trail |
| `/pipeline` | Pipeline control and status |
| `/ml` | Model registry, evaluation reports, confusion-matrix images |

### Health and readiness

`/healthz` is a pure liveness probe and deliberately touches no dependency — a
database blip should drain traffic, not restart every container. `/readyz`
checks PostgreSQL and returns `503` with a per-dependency breakdown when a
check fails, so an orchestrator removes the instance from rotation instead of
killing it.

```bash
curl localhost:8000/healthz     # {"status":"ok","service":"NewsIntel AI"}
curl localhost:8000/readyz      # {"status":"ready","checks":{"database":"ok"}}
```

### Boundaries

The backend calls reusable pipeline and inference components. It does **not**
contain training code, and `newsintel_staging` imports nothing from
`apps/backend` — the teacher pipeline runs in Colab or on a laptop with no
database present.

### Not yet implemented

- **Authentication and authorization.** The API is currently unauthenticated.
  Do not expose it publicly without a proxy in front — see [SECURITY.md](../../SECURITY.md).
- **Rate limiting.**
- **Structured request logging and tracing.**

## Frontend

`apps/frontend/`

Next.js 14 App Router, React 18, TypeScript, Tailwind, ApexCharts + Recharts.

```
app/                 routes — each page is a thin shell around a view
  overview/          summary dashboard
  accidents/         per-type dashboards
  disasters/
  crime/
  crops/
  articles/[id]      article detail with evidence display
  events/[id]        event detail: entities, relations, cited sentences
  pipeline/          pipeline status
  audit/             audit trail
  ml/models/         model registry view
  ml/reports/        evaluation reports

src/
  views/             the actual screens (imported by app/ via @/*)
  components/ui/     Card, StatCard, Spinner, ErrorBox, ConfirmModal, ...
  components/layout/ Sidebar, TopHeader, Layout
  charts/            Area, Bar, Donut, HorizontalBar, IncidentTable
  hooks/             useEvents, useAudit, usePipeline
  constants/         navigation, theme
  types/             shared TypeScript types
```

`@/*` maps to `./src/*` (see `tsconfig.json`).

The frontend holds user-facing concerns only: search, exploration, evidence
display, entity and relation visualisation, and API integration. It contains no
model code and no credentials. Anything reaching the browser via
`NEXT_PUBLIC_*` is public by definition.

### Not yet implemented

- Authentication UI (there is no auth to build a UI for yet)
- Knowledge-graph visualisation — relations are shown as a list, not a graph
- User feedback capture

## Local development

```bash
make backend     # uvicorn on :8000
make frontend    # next dev on :3000
make up          # both plus PostgreSQL and Redis via Docker Compose
```

See [../deployment/deployment-guide.md](../deployment/deployment-guide.md).
