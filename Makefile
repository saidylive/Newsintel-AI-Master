# NewsIntel AI — developer entry points.
#
#   make help                              list every target
#   make setup                             install backend, ML, and frontend deps
#   make test                              run all Python suites
#   make train MODEL=event_detection
#   make publish MODEL=event_detection DRY_RUN=1
#
# Targets marked [planned] in `make help` are not implemented yet and will say
# so rather than pretending to succeed.

SHELL      := /bin/bash
ROOT       := $(shell pwd)
VENV       := $(ROOT)/apps/backend/.venv
PY         := $(VENV)/bin/python
PIP        := $(VENV)/bin/pip
# The interpreter that CREATES the venv — not $(PY), which is the one inside it.
# Both pyproject files require >=3.11 while a stock macOS `python3` is still
# 3.9, so bootstrapping with `python3` builds a venv that then fails at install
# with "requires a different Python: 3.9.6 not in '>=3.11'". Override if your
# 3.11+ is named differently:  make setup BASE_PYTHON=python3.13
BASE_PYTHON ?= python3.12
BACKEND    := $(ROOT)/apps/backend
FRONTEND   := $(ROOT)/apps/frontend
COMPOSE    := $(ROOT)/infrastructure/docker/docker-compose.yml
# Route Compose variable substitution (e.g. NEWSINTEL_DATA_DIR) through the root
# .env — Compose otherwise looks beside the compose file, which has no .env.
DC         := docker compose --env-file $(ROOT)/.env -f $(COMPOSE)

MODEL   ?=
DRY_RUN ?= 1

.DEFAULT_GOAL := help
.PHONY: help setup setup-python setup-frontend backend frontend up down logs \
        migrate bootstrap \
        test test-backend test-ml lint format train evaluate publish \
        registry registry-write notebooks smoke clean lint-debt lockfile \
        import-events import-articles publish-dataset

# ─────────────────────────────────────────────────────────────────────────────

help: ## Show this help
	@echo "NewsIntel AI — make targets"
	@echo
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Variables:  MODEL=<name>   DRY_RUN=1|0"
	@echo "Models:     event_detection event_classification evidence_selection"
	@echo "            named_entity_recognition relation_extraction"

# ── Setup ────────────────────────────────────────────────────────────────────

setup: setup-python setup-frontend ## Install all dependencies

setup-python: ## Create the venv and install backend + ML dependencies
	@test -d $(VENV) || command -v $(BASE_PYTHON) >/dev/null || { \
		echo "error: $(BASE_PYTHON) not found, and the repo requires Python >=3.11."; \
		echo "       install it (brew install python@3.12) or point at your own:"; \
		echo "       make setup BASE_PYTHON=python3.13"; exit 1; }
	@test -d $(VENV) || $(BASE_PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e "$(BACKEND)[dev]"
	$(PIP) install -e ".[dev]"
	@echo "python env ready, $(VENV)"

setup-frontend: ## Install frontend npm dependencies
	cd $(FRONTEND) && npm ci

lockfile: ## Regenerate apps/frontend/package-lock.json (Linux, via Docker)
	@# npm prunes optional dependencies that do not apply to the current
	@# platform out of the lockfile. A lock generated on macOS is therefore
	@# missing packages that Linux CI requires, and `npm ci` fails there with
	@# "Missing: @emnapi/core ... from lock file". Generating on Linux with the
	@# npm CI actually runs keeps the lock valid everywhere. Never hand-edit it,
	@# and do not commit a lock produced by a bare `npm install` on macOS.
	cd $(FRONTEND) && rm -rf node_modules package-lock.json && \
		docker run --rm -v "$$PWD":/w -w /w node:20 \
		npm install --no-audit --no-fund
	@echo "lockfile regenerated, $(FRONTEND)/package-lock.json"

# ── Run ──────────────────────────────────────────────────────────────────────

backend: ## Run the FastAPI dev server on :8000
	cd $(BACKEND) && $(VENV)/bin/uvicorn app.main:app --reload --port 8000

frontend: ## Run the Next.js dev server on :3000
	cd $(FRONTEND) && npm run dev

up: ## Start the full stack with Docker Compose (detached; use `make logs` to follow)
	$(DC) up --build -d

down: ## Stop the Docker Compose stack
	$(DC) down

logs: ## Tail Docker Compose logs
	$(DC) logs -f

migrate: ## Apply Alembic migrations inside the backend container (stack must be up)
	$(DC) exec backend alembic upgrade head

bootstrap: ## First-run: start the stack, wait for health, then migrate the schema
	$(DC) up --build -d --wait
	$(DC) exec backend alembic upgrade head
	@echo "stack up and schema migrated — now run 'make import-events'"

import-events: ## Load the promotion payload into Postgres (idempotent upsert on incident_id)
	$(DC) exec backend python -m app.services.importers events

import-articles: ## Load only the incident-member article bodies into Postgres (idempotent)
	$(DC) exec backend python -m app.services.importers articles

# ── Quality ──────────────────────────────────────────────────────────────────

test: test-ml test-backend ## Run every Python test suite

test-ml: ## Run the staging-pipeline, serving, and NLP suites
	$(PY) -m pytest tests newsintel_staging/tests newsintel_serving/tests -q

test-backend: ## Run the backend suite (needs its own working directory)
	cd $(BACKEND) && $(PY) -m pytest tests -q

# Enforced set. newsintel_staging/ and scripts/ carry pre-existing style debt
# that predates linting; see `make lint-debt`. Paying it down is on the roadmap.
LINT_PATHS := ml pipelines newsintel_serving tests

lint: ## Ruff check (enforced paths) + Next lint (frontend)
	$(PY) -m ruff check $(LINT_PATHS)
	cd $(FRONTEND) && npm run lint

lint-debt: ## Report pre-existing lint debt in legacy packages (does not fail)
	-$(PY) -m ruff check newsintel_staging scripts --statistics

format: ## Ruff autofix + import sort on the enforced paths
	$(PY) -m ruff check --fix $(LINT_PATHS)

# ── ML ───────────────────────────────────────────────────────────────────────

train: ## Train one model — make train MODEL=event_detection
	@test -n "$(MODEL)" || { $(PY) -m ml.training --list; echo; echo "usage: make train MODEL=<name>"; exit 2; }
	$(PY) -m ml.training --model $(MODEL) --config ml/configs/$(MODEL).yaml

evaluate: ## Evaluate one model — make evaluate MODEL=event_detection
	@test -n "$(MODEL)" || { $(PY) -m ml.evaluation --list; echo; echo "usage: make evaluate MODEL=<name>"; exit 2; }
	$(PY) -m ml.evaluation --model $(MODEL) --config ml/configs/$(MODEL).yaml

publish: ## Publish to Hugging Face — make publish MODEL=event_detection DRY_RUN=1
	@test -n "$(MODEL)" || { echo "usage: make publish MODEL=<name> [DRY_RUN=0]"; exit 2; }
	$(PY) -m ml.publishing --model $(MODEL) $(if $(filter 0,$(DRY_RUN)),--publish,)

publish-dataset: ## Publish corpus to HF (public metadata + private full text) — make publish-dataset NAMESPACE=you [DRY_RUN=0]
	@test -n "$(NAMESPACE)" || { echo "usage: make publish-dataset NAMESPACE=<hf-user> [DRY_RUN=0]"; exit 2; }
	$(PY) scripts/publish_dataset.py --namespace $(NAMESPACE) $(if $(filter 0,$(DRY_RUN)),--publish,)

registry: ## Validate model_registry.yaml against the code registry
	$(PY) -m ml.publishing.validate_registry

registry-write: ## Regenerate model_registry.yaml from ml/common/registry.py
	$(PY) -m ml.publishing.validate_registry --write

notebooks: ## Regenerate the Colab notebooks from the ml/ sources
	$(PY) -m ml.tools.build_notebooks

smoke: ## End-to-end smoke test of the ONNX serving path
	$(PY) scripts/smoke_test_serving.py

# ── Housekeeping ─────────────────────────────────────────────────────────────

clean: ## Remove Python caches and build artifacts
	find . -type d -name __pycache__ -not -path "*/.venv/*" -not -path "*/node_modules/*" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache
	@echo "cleaned"
