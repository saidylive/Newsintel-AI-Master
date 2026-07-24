"""Runtime-editable application settings.

A small, explicit allowlist of settings the admin panel may change at runtime.
Each has a type, a default (drawn from the env-based ``Settings`` so the two
stay consistent), and human-facing metadata. A DB override, when present, wins
over the env default; secrets are never part of this surface.

Consumers read effective values through ``effective(db)`` (or the convenience
resolvers), so a change in the admin UI takes effect without a redeploy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.app_setting import AppSetting

SettingType = Literal["string", "int", "float", "bool", "enum"]


@dataclass(frozen=True)
class SettingSpec:
    key: str
    label: str
    type: SettingType
    group: str
    description: str
    default: Callable[[], Any]           # pulled from env Settings, lazily
    choices: tuple[str, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None

    def coerce(self, raw: Any) -> Any:
        if self.type == "bool":
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
        if self.type == "int":
            return int(raw)
        if self.type == "float":
            return float(raw)
        return str(raw)

    def validate(self, value: Any) -> None:
        if self.type == "enum" and self.choices and value not in self.choices:
            raise ValueError(f"{self.key}: must be one of {self.choices}")
        if self.type in ("int", "float"):
            if self.minimum is not None and value < self.minimum:
                raise ValueError(f"{self.key}: must be ≥ {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f"{self.key}: must be ≤ {self.maximum}")


def _s() -> Any:
    return get_settings()


# The allowlist. Anything not here cannot be set via the API. No secrets.
ALLOWLIST: dict[str, SettingSpec] = {
    s.key: s for s in [
        SettingSpec(
            "llm_provider", "LLM provider", "enum", "Extraction",
            "Which backend the extraction pipeline calls.",
            default=lambda: _s().llm_provider,
            choices=("fake", "ollama", "openai", "groq", "openrouter"),
        ),
        SettingSpec(
            "groq_model", "Groq model", "string", "Extraction",
            "Model id used when the provider is groq.",
            default=lambda: _s().groq_model,
        ),
        SettingSpec(
            "openai_model", "OpenAI model", "string", "Extraction",
            "Model id used when the provider is openai.",
            default=lambda: _s().openai_model,
        ),
        SettingSpec(
            "ollama_model", "Ollama model", "string", "Extraction",
            "Model id used when the provider is ollama.",
            default=lambda: _s().ollama_model,
        ),
        SettingSpec(
            "extraction_max_attempts", "Max extraction attempts", "int", "Extraction",
            "How many times a failing extraction is retried before giving up.",
            default=lambda: _s().extraction_max_attempts, minimum=1, maximum=10,
        ),
        SettingSpec(
            "analytics_backend", "Analytics backend", "enum", "Analytics",
            "Where analytics queries run.",
            default=lambda: _s().analytics_backend, choices=("postgres", "clickhouse"),
        ),
    ]
}


def _overrides(db: Session) -> dict[str, Any]:
    rows = db.scalars(select(AppSetting)).all()
    return {r.key: r.value for r in rows if r.key in ALLOWLIST}


def effective(db: Session) -> list[dict[str, Any]]:
    """Every allowlisted setting with its effective value and provenance."""
    overrides = _overrides(db)
    out = []
    for spec in ALLOWLIST.values():
        overridden = spec.key in overrides
        value = overrides[spec.key] if overridden else spec.default()
        out.append({
            "key": spec.key,
            "label": spec.label,
            "type": spec.type,
            "group": spec.group,
            "description": spec.description,
            "choices": list(spec.choices) if spec.choices else None,
            "value": value,
            "default": spec.default(),
            "source": "override" if overridden else "env-default",
        })
    return out


def get_value(db: Session, key: str) -> Any:
    """Effective value for one key: DB override if present, else env default."""
    spec = ALLOWLIST.get(key)
    if spec is None:
        raise KeyError(key)
    row = db.get(AppSetting, key)
    return row.value if row is not None else spec.default()


def set_value(db: Session, key: str, raw: Any, updated_by: str | None) -> Any:
    spec = ALLOWLIST.get(key)
    if spec is None:
        raise KeyError(f"{key!r} is not an editable setting")
    value = spec.coerce(raw)
    spec.validate(value)
    row = db.get(AppSetting, key)
    if row is None:
        row = AppSetting(key=key, value=value, updated_by=updated_by)
        db.add(row)
    else:
        row.value = value
        row.updated_by = updated_by
    db.commit()
    return value


def reset_value(db: Session, key: str) -> None:
    """Drop a DB override so the env default applies again."""
    if key not in ALLOWLIST:
        raise KeyError(key)
    row = db.get(AppSetting, key)
    if row is not None:
        db.delete(row)
        db.commit()
