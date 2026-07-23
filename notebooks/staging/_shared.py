"""Shared notebook boilerplate for ``notebooks/staging/``.

Every staging notebook starts with::

    from notebooks.staging._shared import setup, paths
    setup()

``setup()`` is idempotent — calling it twice is safe. It performs only
boilerplate (path resolution, ``.env`` loading, autoreload, ``nest_asyncio``,
logging baseline). Real pipeline logic lives in the (forthcoming)
``newsintel_staging`` package and the per-notebook *Work* sections.

This module never imports from ``newsintel_staging`` so it remains usable
before that package is scaffolded.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #


def _find_repo_root() -> Path:
    """Walk up from this file until the repo root is found.

    Anchored on ``pyproject.toml`` + ``notebooks/`` rather than ``backend/``:
    the FastAPI service moved to ``apps/backend/`` in the monorepo restructure,
    and a marker that survives future app-layer moves is the safer anchor.
    ``NEWSINTEL_ROOT`` overrides everything (Colab mounts the repo on Drive).
    """
    env = os.environ.get("NEWSINTEL_ROOT")
    if env and Path(env).is_dir():
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "notebooks").is_dir():
            return parent
    return here.parents[2]


REPO_ROOT: Path = _find_repo_root()
BACKEND_DIR: Path = REPO_ROOT / "apps" / "backend"
DATA_DIR: Path = REPO_ROOT / "data"
STAGING_DIR: Path = DATA_DIR / "staging"
KAGGLE_DIR: Path = DATA_DIR / "kaggle"
LLM_CALLS_DIR: Path = DATA_DIR / "llm_calls"


@dataclass(frozen=True)
class Paths:
    """All file paths the staging pipeline reads or writes.

    Notebooks import this and reference attributes — they never hardcode
    paths. When ``newsintel_staging.io_paths`` lands, this class will
    delegate to it; for now the constants live here.
    """

    repo_root: Path = REPO_ROOT
    backend: Path = BACKEND_DIR
    data: Path = DATA_DIR
    staging: Path = STAGING_DIR
    kaggle: Path = KAGGLE_DIR
    llm_calls_dir: Path = LLM_CALLS_DIR

    # ---- Raw input -------------------------------------------------------- #
    raw_kaggle_csv: Path = (
        KAGGLE_DIR / "sanjidh090__resultpf" / "bd_eng_news_daily.csv"
    )

    # ---- Stage outputs ---------------------------------------------------- #
    s01_canonical_articles: Path = STAGING_DIR / "01_canonical_articles.parquet"
    s02_cleaned_articles: Path = STAGING_DIR / "02_cleaned_articles.parquet"
    s02_dedup_report: Path = STAGING_DIR / "02_dedup_report.json"
    s02b_prefilter_results: Path = STAGING_DIR / "02b_prefilter_results.parquet"
    s02b_prefilter_decisions: Path = STAGING_DIR / "02b_prefilter_decisions.parquet"
    s02b_prefilter_report: Path = STAGING_DIR / "02b_prefilter_report.json"
    s03_pass1_results: Path = STAGING_DIR / "03_pass1_results.parquet"
    s04_pass1_filtered: Path = STAGING_DIR / "04_pass1_filtered.parquet"
    s04_pass1_filter_report: Path = STAGING_DIR / "04_pass1_filter_report.json"
    s05_pass2_accident: Path = STAGING_DIR / "05_pass2_accident.parquet"
    s06_pass2_disaster: Path = STAGING_DIR / "06_pass2_disaster.parquet"
    s07_pass2_crop_report: Path = STAGING_DIR / "07_pass2_crop_report.parquet"
    s07b_pass2_crime: Path = STAGING_DIR / "07b_pass2_crime.parquet"
    s08_verified_events: Path = STAGING_DIR / "08_verified_events.parquet"
    s08_verification_report: Path = STAGING_DIR / "08_verification_report.json"
    s09_located_events: Path = STAGING_DIR / "09_located_events.parquet"
    s09_location_report: Path = STAGING_DIR / "09_location_report.json"
    s10_normalized_events: Path = STAGING_DIR / "10_normalized_events.parquet"
    s10_number_report: Path = STAGING_DIR / "10_number_report.json"
    s11_incidents_accident: Path = STAGING_DIR / "11_incidents_accident.parquet"
    s11_incidents_disaster: Path = STAGING_DIR / "11_incidents_disaster.parquet"
    s11_incidents_crop_report: Path = STAGING_DIR / "11_incidents_crop_report.parquet"
    s11_incidents_crime: Path = STAGING_DIR / "11_incidents_crime.parquet"
    s11_incidents_number_history: Path = (
        STAGING_DIR / "11_incidents_number_history.parquet"
    )
    s11_clustering_report: Path = STAGING_DIR / "11_clustering_report.json"
    s12_evaluation_metrics: Path = STAGING_DIR / "12_evaluation_metrics.json"
    s12_evaluation_summary: Path = STAGING_DIR / "12_evaluation_summary.txt"
    s13_promotion_payload: Path = STAGING_DIR / "13_promotion_payload.parquet"

    # ---- LLM cost log ----------------------------------------------------- #
    llm_calls_log: Path = LLM_CALLS_DIR / "llm_calls.jsonl"


paths = Paths()


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #


def _add_to_sys_path(*entries: Path) -> None:
    for entry in entries:
        s = str(entry)
        if entry.is_dir() and s not in sys.path:
            sys.path.insert(0, s)


def _load_env() -> Path | None:
    """Load the first ``.env`` found into ``os.environ`` if python-dotenv is
    installed.

    Root ``.env`` is the canonical location since the monorepo restructure;
    ``apps/backend/.env`` is still honoured so existing checkouts keep working.
    Returns the path that was loaded (or ``None`` if no file/lib found).
    """
    env_path = next((p for p in (REPO_ROOT / ".env", BACKEND_DIR / ".env") if p.is_file()), None)
    if env_path is None:
        return None
    try:
        from dotenv import load_dotenv
    except ImportError:
        return None
    load_dotenv(env_path, override=False)
    return env_path


def _enable_autoreload() -> None:
    """Turn on ``%autoreload 2`` in IPython/Jupyter kernels. No-op elsewhere."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ip = get_ipython()
    if ip is None:
        return
    try:
        ip.run_line_magic("load_ext", "autoreload")
        ip.run_line_magic("autoreload", "2")
    except Exception:
        # Already loaded or running in a non-IPython kernel.
        pass


def _apply_nest_asyncio() -> None:
    """Allow nested event loops inside Jupyter. No-op if not installed."""
    try:
        import nest_asyncio

        nest_asyncio.apply()
    except ImportError:
        pass


def _configure_logging(level: int = logging.INFO) -> None:
    """Set a sensible default logger format. Idempotent."""
    root = logging.getLogger()
    if root.handlers:
        # Already configured (or running inside Jupyter). Just bump the level.
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def _ensure_runtime_dirs() -> None:
    for d in (STAGING_DIR, LLM_CALLS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def setup(log_level: int = logging.INFO) -> Paths:
    """Run every piece of notebook boilerplate exactly once.

    Safe to call repeatedly; the work is cached.

    Returns
    -------
    Paths
        The frozen ``Paths`` dataclass so callers can chain
        ``paths = setup()`` and avoid a second import line.
    """
    _add_to_sys_path(REPO_ROOT, BACKEND_DIR)
    _load_env()
    _enable_autoreload()
    _apply_nest_asyncio()
    _configure_logging(log_level)
    _ensure_runtime_dirs()
    return paths


# --------------------------------------------------------------------------- #
# Convenience helpers (no pipeline logic — pure boilerplate)
# --------------------------------------------------------------------------- #


def env(name: str, default: str | None = None) -> str | None:
    """Convenience wrapper around ``os.environ.get`` to keep notebook cells short."""
    return os.environ.get(name, default)


__all__ = [
    "Paths",
    "paths",
    "setup",
    "env",
    "REPO_ROOT",
    "BACKEND_DIR",
    "DATA_DIR",
    "STAGING_DIR",
    "KAGGLE_DIR",
    "LLM_CALLS_DIR",
]
