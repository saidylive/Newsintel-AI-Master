"""Repository and data path resolution — a single source of truth.

Two roots, deliberately distinct:

- ``CHECKOUT_ROOT`` — the git checkout. Committed artifacts live here
  (``model_registry.yaml``), regardless of where the heavy data is mounted.
- ``DATA_ROOT`` — where the large, git-ignored data lives (``data/staging``,
  ``data/llm_calls``, ``reports/generic``). Defaults to the checkout, but
  ``NEWSINTEL_ROOT`` overrides it so a container or a Google Drive mount holding
  the parquets and reports can point elsewhere.

Both roots are resolved by walking up to a repository marker rather than by
counting ``.parent`` hops. The count-based form silently broke when the app
moved from ``backend/`` to ``apps/backend/`` in the monorepo restructure — the
resolved path landed one directory too shallow (``apps/data/staging`` instead of
``data/staging``). Anchoring on a marker survives future moves.
"""
from __future__ import annotations

import os
from pathlib import Path

# Markers that identify the repository root. Both exist ONLY at the true root:
# model_registry.yaml is committed there and survives into deploy images (where
# .git may be stripped); .git covers a normal checkout. pyproject.toml is
# deliberately excluded — apps/backend has its own, so it would stop the walk
# one level too shallow, which is the exact bug this module exists to prevent.
_ROOT_MARKERS = ("model_registry.yaml", ".git")


def _walk_up_to_root(start: Path) -> Path:
    resolved = start.resolve()
    for parent in resolved.parents:
        if any((parent / m).exists() for m in _ROOT_MARKERS):
            return parent
    # No marker found — e.g. a deploy image that copies only apps/backend and
    # strips .git, so neither model_registry.yaml nor .git is present. Fall back
    # to the historical count-based location when the tree is deep enough, else
    # the filesystem root. Must never raise at import time (a shallow container
    # path like /app/app/core/paths.py has fewer than five parents).
    parents = resolved.parents
    return parents[4] if len(parents) > 4 else parents[-1]


CHECKOUT_ROOT: Path = _walk_up_to_root(Path(__file__))


def _data_root() -> Path:
    env = os.environ.get("NEWSINTEL_ROOT")
    if env and Path(env).is_dir():
        return Path(env).resolve()
    return CHECKOUT_ROOT


DATA_ROOT: Path = _data_root()

STAGING_DIR: Path = DATA_ROOT / "data" / "staging"
LLM_CALLS_DIR: Path = DATA_ROOT / "data" / "llm_calls"
LLM_CALLS_LOG: Path = LLM_CALLS_DIR / "llm_calls.jsonl"

__all__ = [
    "CHECKOUT_ROOT",
    "DATA_ROOT",
    "STAGING_DIR",
    "LLM_CALLS_DIR",
    "LLM_CALLS_LOG",
]
