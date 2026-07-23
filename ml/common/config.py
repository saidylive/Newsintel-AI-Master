"""Configuration overlay for the training and evaluation modules.

Every training module declares its hyper-parameters as an in-file ``CFG`` dict
so the generated Colab notebook is readable and runnable on its own. This module
layers reproducible, file-driven configuration on top of that default:

    CFG = {...}                                     # readable default
    CFG = apply_overrides("named_entity_recognition", CFG)

Precedence, lowest to highest:

1. the in-file ``CFG`` default
2. ``ml/configs/<model_key>.yaml``  (or ``$NEWSINTEL_CONFIG``, an explicit path)
3. environment variables ``NEWSINTEL_<MODEL_KEY>_<SETTING>``  (upper-case)

Everything degrades to a no-op rather than raising: a Colab runtime with no
checkout, no PyYAML, or no config file still trains with the in-file defaults.
The chosen source is printed so a surprising hyper-parameter is traceable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

__all__ = ["repo_root", "config_path", "load_config", "apply_overrides"]


def repo_root() -> Path:
    """Resolve the repository root.

    ``NEWSINTEL_ROOT`` wins (Colab mounts the repo on Drive). Otherwise walk up
    from this file looking for the ``pyproject.toml`` marker.
    """
    env = os.environ.get("NEWSINTEL_ROOT")
    if env and Path(env).is_dir():
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return here.parents[2]


def config_path(model_key: str) -> Path:
    """Path to a model's YAML config. ``$NEWSINTEL_CONFIG`` overrides."""
    explicit = os.environ.get("NEWSINTEL_CONFIG")
    if explicit:
        return Path(explicit)
    return repo_root() / "ml" / "configs" / f"{model_key}.yaml"


def _read_yaml(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        import yaml
    except ImportError:
        return None
    try:
        loaded = yaml.safe_load(path.read_text()) or {}
    except Exception:
        return None
    return loaded if isinstance(loaded, dict) else None


def _coerce(raw: str, like: Any) -> Any:
    """Coerce an env-var string toward the type of the value it replaces."""
    if isinstance(like, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(like, int) and not isinstance(like, bool):
        try:
            return int(raw)
        except ValueError:
            pass
    if isinstance(like, float):
        try:
            return float(raw)
        except ValueError:
            pass
    if isinstance(like, (list, dict)):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
    return raw


def load_config(model_key: str) -> dict[str, Any]:
    """Return the ``training:`` block of a model's YAML config, or ``{}``."""
    data = _read_yaml(config_path(model_key))
    if not data:
        return {}
    block = data.get("training")
    return dict(block) if isinstance(block, dict) else {}


def apply_overrides(model_key: str, defaults: dict[str, Any], *,
                    verbose: bool = True) -> dict[str, Any]:
    """Overlay YAML then environment settings onto ``defaults``.

    Only keys already present in ``defaults`` are overridden — a typo in a
    config file cannot silently introduce a setting the module never reads.
    Unknown keys are reported instead.
    """
    cfg = dict(defaults)
    applied: list[str] = []

    from_yaml = load_config(model_key)
    unknown = sorted(set(from_yaml) - set(cfg))
    for key, value in from_yaml.items():
        if key in cfg:
            cfg[key] = value
            applied.append(f"{key}=yaml")

    prefix = f"NEWSINTEL_{model_key.upper()}_"
    for key in list(cfg):
        raw = os.environ.get(prefix + key.upper())
        if raw is not None:
            cfg[key] = _coerce(raw, defaults.get(key))
            applied.append(f"{key}=env")

    if verbose:
        src = config_path(model_key)
        where = str(src) if src.is_file() else "in-file defaults only"
        print(f"config, {model_key}, source: {where}")
        if applied:
            print(f"config, overrides applied: {', '.join(applied)}")
        if unknown:
            print(f"config, WARNING ignored unknown keys in {src.name}: {unknown}")
    return cfg
