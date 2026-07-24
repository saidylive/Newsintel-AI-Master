"""Guard against the monorepo path-resolution bug.

When the app moved from ``backend/`` to ``apps/backend/``, several modules
resolved the repo root by counting ``.parent`` hops and silently landed one
level too shallow (``apps/data/staging`` instead of ``data/staging``), breaking
the /staging and /audit endpoints. These tests anchor the fix.
"""
from pathlib import Path

from app.core.paths import CHECKOUT_ROOT, DATA_ROOT, LLM_CALLS_LOG, STAGING_DIR


def test_checkout_root_is_the_repository_root_not_apps_backend() -> None:
    # The root carries the committed registry; apps/backend has its own
    # pyproject.toml and must NOT be mistaken for the root.
    assert (CHECKOUT_ROOT / "model_registry.yaml").is_file()
    assert CHECKOUT_ROOT.name != "backend"
    assert (CHECKOUT_ROOT / "apps" / "backend").is_dir()


def test_data_paths_hang_off_the_repo_root_not_apps() -> None:
    # The exact regression: these must be <root>/data/..., never <root>/apps/data.
    assert STAGING_DIR == DATA_ROOT / "data" / "staging"
    assert LLM_CALLS_LOG == DATA_ROOT / "data" / "llm_calls" / "llm_calls.jsonl"
    assert "apps" not in STAGING_DIR.relative_to(DATA_ROOT).parts


def test_data_root_defaults_to_checkout_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("NEWSINTEL_ROOT", raising=False)
    # Re-resolve with the env cleared.
    import importlib

    import app.core.paths as paths
    importlib.reload(paths)
    try:
        assert paths.DATA_ROOT == paths.CHECKOUT_ROOT
        assert paths.STAGING_DIR == paths.CHECKOUT_ROOT / "data" / "staging"
    finally:
        importlib.reload(paths)


def test_data_root_follows_newsintel_root_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NEWSINTEL_ROOT", str(tmp_path))
    import importlib

    import app.core.paths as paths
    importlib.reload(paths)
    try:
        assert paths.DATA_ROOT == tmp_path.resolve()
        assert paths.STAGING_DIR == tmp_path.resolve() / "data" / "staging"
    finally:
        monkeypatch.delenv("NEWSINTEL_ROOT", raising=False)
        importlib.reload(paths)
