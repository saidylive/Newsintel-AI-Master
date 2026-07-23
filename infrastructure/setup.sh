#!/usr/bin/env bash
# NewsIntel AI — first-time dev setup
# Usage: bash infra/setup.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FRONTEND_DIR="$REPO_ROOT/frontend"

echo "── NewsIntel AI setup ──────────────────────────────────────────"

# ── 1. infra/.env ────────────────────────────────────────────────────────────
INFRA_ENV="$REPO_ROOT/infra/.env"
if [ ! -f "$INFRA_ENV" ]; then
  cp "$REPO_ROOT/infra/.env.example" "$INFRA_ENV"
  echo "✓  Created infra/.env from .env.example — edit API keys before starting"
else
  echo "✓  infra/.env already exists"
fi

# ── 2. TailAdmin frontend ────────────────────────────────────────────────────
# Clone TailAdmin into frontend/ if it hasn't been set up yet.
# Detect by checking for TailAdmin's vite.config.ts (TypeScript).
if [ ! -f "$FRONTEND_DIR/tsconfig.json" ]; then
  echo ""
  echo "── Setting up TailAdmin frontend ───────────────────────────────"

  # Backup existing pages so we can re-apply them after scaffolding
  PAGES_BACKUP=""
  if [ -d "$FRONTEND_DIR/src" ]; then
    PAGES_BACKUP=$(mktemp -d)
    # Preserve the pre-built newsintel TypeScript module (priority) plus any old JSX dirs
    cp -r "$FRONTEND_DIR/src/newsintel" "$PAGES_BACKUP/" 2>/dev/null || true
    cp -r "$FRONTEND_DIR/src/pages"     "$PAGES_BACKUP/" 2>/dev/null || true
    cp -r "$FRONTEND_DIR/src/hooks"     "$PAGES_BACKUP/" 2>/dev/null || true
    cp -r "$FRONTEND_DIR/src/utils"     "$PAGES_BACKUP/" 2>/dev/null || true
    cp -r "$FRONTEND_DIR/src/api"       "$PAGES_BACKUP/" 2>/dev/null || true
    echo "  Backed up existing src/newsintel, pages, hooks, utils, api → $PAGES_BACKUP"
  fi

  # Scaffold TailAdmin into a temp dir then move into frontend/
  TMP_DIR=$(mktemp -d)
  echo "  Cloning TailAdmin template…"
  npx --yes degit TailAdmin/free-react-tailwind-admin-dashboard "$TMP_DIR"

  # Replace frontend/ contents (keep Dockerfile.dev)
  DOCKERFILE_BACKUP=$(mktemp)
  cp "$FRONTEND_DIR/Dockerfile.dev" "$DOCKERFILE_BACKUP" 2>/dev/null || true

  rm -rf "$FRONTEND_DIR"
  mv "$TMP_DIR" "$FRONTEND_DIR"
  cp "$DOCKERFILE_BACKUP" "$FRONTEND_DIR/Dockerfile.dev" 2>/dev/null || true

  # Restore project-specific source folders
  if [ -n "$PAGES_BACKUP" ]; then
    mkdir -p "$FRONTEND_DIR/src/newsintel"
    # Restore the TypeScript newsintel module first (takes priority)
    if [ -d "$PAGES_BACKUP/newsintel" ]; then
      cp -r "$PAGES_BACKUP/newsintel/." "$FRONTEND_DIR/src/newsintel/"
      echo "  Restored src/newsintel/ (TypeScript pages)"
    fi
    # Restore legacy JSX dirs into newsintel/ if TS counterpart is absent
    for d in pages hooks utils api; do
      if [ -d "$PAGES_BACKUP/$d" ] && [ ! -d "$FRONTEND_DIR/src/newsintel/$d" ]; then
        cp -r "$PAGES_BACKUP/$d" "$FRONTEND_DIR/src/newsintel/$d"
        echo "  Restored src/$d → src/newsintel/$d"
      fi
    done
    rm -rf "$PAGES_BACKUP"
  fi

  echo "  Installing frontend dependencies (+ apexcharts)…"
  cd "$FRONTEND_DIR"
  npm install
  npm install apexcharts react-apexcharts

  # Patch TailAdmin's App.tsx to include NewsIntel routes
  node "$REPO_ROOT/infra/patch_tailadmin.mjs" "$FRONTEND_DIR"

  echo "✓  TailAdmin frontend ready at frontend/"
else
  echo "✓  frontend/ already set up (tsconfig.json present)"
fi

# ── 3. Docker Compose up ─────────────────────────────────────────────────────
echo ""
echo "── Starting services with Docker Compose ───────────────────────"
cd "$REPO_ROOT/infra"
docker compose up -d --build

echo ""
echo "✅  All services started:"
echo "    Frontend  →  http://localhost:3000"
echo "    Backend   →  http://localhost:8000"
echo "    API docs  →  http://localhost:8000/docs"
echo ""
echo "    To include ClickHouse:"
echo "    docker compose --profile clickhouse up -d"
echo ""
echo "    To run DB migrations:"
echo "    docker compose exec backend alembic upgrade head"
