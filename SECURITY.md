# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security problems.

Report privately via GitHub's [private vulnerability
reporting](https://github.com/saidylive/Newsintel-AI-Master/security/advisories/new)
on this repository.

Include what you found, how to reproduce it, and the impact you believe it has.
Expect an initial acknowledgement within a few days — this is a personally
maintained project, not a staffed product, so please size your expectations
accordingly.

## Scope

In scope:

- The FastAPI service under `apps/backend/`
- The Next.js application under `apps/frontend/`
- The inference service under `newsintel_serving/`
- The publishing tooling under `ml/publishing/`
- Any credential, token, or private data accidentally committed to this
  repository

Out of scope:

- The Hugging Face model repositories themselves (report those to Hugging Face)
- Vulnerabilities in third-party dependencies with no exploit path through this
  code — please report those upstream
- Model behaviour: incorrect extractions, biased outputs, or hallucinated
  fields are quality issues, not vulnerabilities. Open a normal issue, and see
  [Limitations and responsible use](README.md#limitations-and-responsible-use).

## Secrets

If you believe a credential has been committed to this repository, report it
privately and immediately. Do not include the credential value in the report —
reference the file and commit instead.

Known handling in this repository:

- All `.env` files are git-ignored; only `.env.example` (placeholders only) is
  tracked.
- The publishing script resolves the Hugging Face token from the environment,
  the Colab secret store, a local `.env`, or `hf auth login` — never from a
  literal in source. It reports *which* source a token came from so a stale
  read-scope token shadowing a fresh write-scope one is visible rather than
  mysterious.
- No model weights, checkpoints, or corpora are tracked in git.

## Deployment guidance

The default configuration in `.env.example` and
`infrastructure/docker/docker-compose.yml` is for **local development**. Before
exposing any of it publicly:

- Replace every placeholder credential, and **set a strong `JWT_SECRET`**
  (`openssl rand -hex 32`). The default in `.env.example` is public and for
  local dev only — anyone with it can forge admin tokens.
- Change or disable the seeded initial admin. Leave `INITIAL_ADMIN_PASSWORD`
  unset in shared environments and create the admin out of band.
- Put the backend behind TLS. Write endpoints require an admin JWT, but reads
  are intentionally open and the API is **not rate-limited** — front it with a
  reverse proxy that terminates TLS and throttles requests.
- Restrict CORS to your actual frontend origin.
- Do not expose PostgreSQL, Redis, or ClickHouse ports to the internet.

### Authentication notes

- Passwords are stored only as argon2id hashes; login is timing-equalised and
  returns one generic message, so it does not reveal whether an account exists.
- Access and refresh tokens carry a `type` claim and cannot be substituted for
  one another. Tokens are not revocable server-side yet — keep the access-token
  lifetime short (the default is 30 minutes).
- The admin config surface is an explicit allowlist; API keys and other secrets
  are never editable through it and remain environment-only.
