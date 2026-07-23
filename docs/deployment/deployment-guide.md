# Deployment guide

## Before anything else

The shipped configuration is for **local development**. The API has no
authentication. Do not expose it publicly without addressing the checklist at
the end of this document and in [SECURITY.md](../../SECURITY.md).

## Local — Docker Compose

```bash
cp .env.example .env       # then fill it in
make up                    # build and start everything
make logs                  # follow
make down                  # stop
```

Compose file: `infrastructure/docker/docker-compose.yml`

| Service | Port | Notes |
|---|---|---|
| `postgres` | 5432 | System of record; healthchecked |
| `redis` | 6379 | Celery broker and result backend |
| `backend` | 8000 | FastAPI with `--reload`; mounts the source |
| `celery` | — | Worker, concurrency 2 |
| `frontend` | 3000 | Next.js dev server |
| `clickhouse` | 8123 / 9000 | Optional: `docker compose --profile clickhouse up` |

Paths in the compose file are relative to `infrastructure/docker/`, so build
contexts point at `../../apps/backend` and `../../apps/frontend`, and `env_file`
reads the repository-root `.env`.

Verify:

```bash
curl localhost:8000/healthz     # {"status":"ok",...}
curl localhost:8000/readyz      # {"status":"ready","checks":{"database":"ok"}}
open http://localhost:3000
```

## Local — without Docker

```bash
make setup       # venv + backend/ML deps + npm install
make backend     # :8000
make frontend    # :3000
```

Requires Python ≥ 3.11, Node ≥ 18, and a reachable PostgreSQL and Redis.

### Migrations

```bash
cd apps/backend
alembic upgrade head
```

Alembic resolves paths relative to `apps/backend/`, so run it from there.

## Production

`[TBD]` — no production deployment exists yet. What follows is the intended
shape, not a description of a running system.

```mermaid
flowchart LR
    cdn["CDN / TLS termination"] --> fe["Frontend<br/>static + SSR"]
    cdn --> proxy["Authenticating reverse proxy"]
    proxy --> api["FastAPI<br/>gunicorn + uvicorn workers"]
    api --> pg[("Managed PostgreSQL")]
    api --> redis[("Managed Redis")]
    api --> serve["ONNX inference<br/>CPU"]
    worker["Celery workers"] --> pg
    worker --> redis
    hf["Hugging Face"] -.->|"bundle download at boot"| serve
```

Inference is CPU-only ONNX INT8, so no GPU is needed to serve. GPUs are needed
only for training, which happens in Colab.

### Backend image

`apps/backend/Dockerfile`. The dev compose file mounts the source and runs
`--reload`; a production image should not. Replace the command with:

```
gunicorn app.main:app -k uvicorn.workers.UvicornWorker -w 4 -b 0.0.0.0:8000
```

### Frontend

`apps/frontend/Dockerfile.dev` is a **development** image. For production:

```bash
cd apps/frontend
npm ci
npm run build
npm start
```

### Model bundles

Serving downloads published bundles from Hugging Face by manifest. Provide a
read-scope `HF_TOKEN` if the repositories are private. Bundles should be warmed
at boot, not on first request, so a cold start does not time out.

## Configuration

Every setting comes from the environment — see [`.env.example`](../../.env.example).
Nothing machine-specific is hard-coded in the code.

| Variable | Purpose |
|---|---|
| `POSTGRES_*` | Database connection |
| `REDIS_*` | Celery broker |
| `NEXT_PUBLIC_API_BASE_URL` | Frontend → backend base URL (**public**) |
| `HF_TOKEN` | Bundle download; read scope is enough to serve |
| `ANALYTICS_BACKEND` | `postgres` or `clickhouse` |
| `LLM_PROVIDER` | Teacher pipeline only; `fake` by default so a fresh clone spends nothing |

Anything prefixed `NEXT_PUBLIC_` is compiled into the browser bundle and is
public by definition. Never put a secret behind that prefix.

## Pre-exposure checklist

- [ ] Every placeholder credential in `.env` replaced
- [ ] TLS terminated in front of the API
- [ ] Authentication in front of the API — **it has none of its own**
- [ ] CORS restricted to the real frontend origin
- [ ] PostgreSQL, Redis, and ClickHouse ports not internet-reachable
- [ ] Backend running without `--reload`, under a process manager
- [ ] `/healthz` wired to liveness, `/readyz` to readiness — not the reverse
- [ ] Database backups configured
- [ ] `LLM_PROVIDER` left at `fake` unless the teacher pipeline is genuinely
      needed in that environment (it costs money and is not needed to serve)

## Monitoring

`[TBD]` — no metrics export, structured logging, or tracing is implemented.
`/healthz` and `/readyz` are the only operational endpoints today.
