"""Shared ML utilities: configuration overlay and the model registry contract.

``ml.common.registry`` re-exports the registry that training, publishing, and
serving all agree on. It physically lives in ``newsintel_staging.extract`` —
that package is imported by name from the backend, the notebooks, Colab, and 27
test modules, so moving it would be a wide, purely cosmetic change. This module
is the canonical *import path* for new code.
"""
from ml.common import config as config  # noqa: F401
from ml.common.config import apply_overrides, load_config, repo_root  # noqa: F401

__all__ = ["config", "apply_overrides", "load_config", "repo_root"]
