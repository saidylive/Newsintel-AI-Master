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

| Prefix | Purpose | Auth |
|---|---|---|
| `/healthz`, `/readyz` | Liveness and readiness probes | open |
| `/auth` | login, refresh, me, change-password | open (login) |
| `/admin/users` | Manage operator accounts | admin |
| `/admin/config` | Runtime settings (allowlist) | admin |
| `/articles` | Import, list, detail, sources | writes: admin |
| `/extraction` | Create and inspect extraction jobs | admin |
| `/events` | Promoted events, list and detail | open (read) |
| `/analytics` | Aggregates by date, district, event type | open (read) |
| `/staging` | Staging-pipeline state | open (read) |
| `/audit` | Pipeline audit trail | open (read) |
| `/pipeline` | Pipeline control and status | writes: admin |
| `/ml` | Model registry + evaluation | open (read) |

### Authentication and authorization

Operator accounts authenticate with JWT (argon2id hashing). The rule is
**writes require an admin; reads and health probes stay open**, so the dashboard
and demo work without a login. `get_current_user` / `require_admin` dependencies
enforce it; an initial admin is seeded from `INITIAL_ADMIN_*` on first startup.

Runtime configuration (`/admin/config`) is an explicit allowlist — LLM
provider/model, thresholds, analytics backend — whose values override the env
defaults without a redeploy. The extraction factory resolves the provider
through this layer. Secrets stay in the environment and are never editable
through the UI. Details in [SECURITY.md](../../SECURITY.md).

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

- **Rate limiting.** Auth protects writes, but requests are not throttled — front
  the API with a reverse proxy before public exposure.
- **Server-side token revocation.** Access tokens are stateless; keep their
  lifetime short.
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

The `/login` page and the admin panel (`/admin` users, `/admin/config`) are
client-gated to admins by an auth context that stores JWTs and transparently
refreshes them on a 401. Backend calls go through the `/api/auth/*` and
`/api/admin/*` proxy paths (namespaced under `/api/` so they never collide with
the `/admin` page routes).

The `/kg` page renders a knowledge graph over the promoted incidents. `GET /kg`
projects each incident onto its district, event type, subtype and entities, then
links any two of those that share an incident — edge weight is the number of
distinct incidents the pair co-occurs in. Nodes are sized by incident count, so
districts and event types surface as hubs and entities hang off them. Filters
(event type, which dimensions to show, a minimum-incident threshold) are applied
server-side; the response is capped to the busiest nodes and reports whether it
was truncated.

The edges are co-occurrence, not extracted relation triples: `event_entities`
currently carries only `vehicle` and `weapon` rows, and no entity-to-entity
relations are persisted. Importing the relation-extraction output would let the
same endpoint serve real triples without changing its response shape.

### Not yet implemented

- Relation-triple edges in the knowledge graph — see above; edges are
  co-occurrence until the RE output is imported
- User feedback capture

## Local development

```bash
make backend     # uvicorn on :8000
make frontend    # next dev on :3000
make up          # both plus PostgreSQL and Redis via Docker Compose
```

See [../deployment/deployment-guide.md](../deployment/deployment-guide.md).
