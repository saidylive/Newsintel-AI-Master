"""
Local model registry backed by a JSON manifest.

Manifest path: models/registry/manifest.json

Schema per entry
----------------
{
  "name":                    str,
  "version":                 str,
  "task":                    str,          # "binary_relevance" | "event_type"
  "status":                  str,          # "staging" | "production" | "archived"
  "model_type":              str,          # "logistic_regression" | "linear_svc"
  "artifact_path":           str,          # relative path to version dir
  "training_dataset_version": str | null,
  "metrics":                 dict,
  "quality_passed":          bool,
  "registered_at":           ISO-datetime str,
  "promoted_at":             ISO-datetime str | null
}

Promotion workflow
------------------
  register()   → status = "staging"
  promote()    → status = "production"  (old production → "archived")
  archive()    → status = "archived"
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_MANIFEST_FILE = "manifest.json"

# Default quality gates — configurable via training.yaml
DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "binary_relevance": {
        "min_f1_event":    0.80,
        "min_recall_event": 0.85,   # High recall — don't miss real events
    },
    "event_type": {
        "min_macro_f1": 0.70,
    },
}


class ModelRegistry:
    """
    File-based model registry.

    Parameters
    ----------
    registry_dir : Directory containing model version sub-folders and manifest.json.
    thresholds   : Override default quality gate thresholds.
    """

    def __init__(
        self,
        registry_dir: Path | str,
        thresholds: Optional[dict] = None,
    ) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / _MANIFEST_FILE
        self.thresholds    = thresholds or DEFAULT_THRESHOLDS
        self._manifest: list[dict[str, Any]] = self._load()

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def register(
        self,
        model_name: str,
        version: str,
        task: str,
        metrics: dict[str, Any],
        model_type: str = "logistic_regression",
        dataset_version: Optional[str] = None,
        artifact_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Add a new model version to the registry (status = staging).

        Returns the registry entry.
        """
        passed = self._quality_check(task, metrics)
        entry: dict[str, Any] = {
            "name":                     model_name,
            "version":                  version,
            "task":                     task,
            "status":                   "staging",
            "model_type":               model_type,
            "artifact_path":            artifact_path or str(
                self.registry_dir / model_name / version
            ),
            "training_dataset_version": dataset_version,
            "metrics":                  metrics,
            "quality_passed":           passed,
            "registered_at":            datetime.now(tz=timezone.utc).isoformat(),
            "promoted_at":              None,
        }
        # Replace if same (name, version) already registered
        self._manifest = [
            e for e in self._manifest
            if not (e["name"] == model_name and e["version"] == version)
        ]
        self._manifest.append(entry)
        self._save()
        logger.info(
            "Registered %s  v=%s  status=staging  quality_passed=%s",
            model_name, version, passed,
        )
        if not passed:
            logger.warning(
                "Model did not pass quality thresholds — will NOT auto-promote."
            )
        return entry

    def promote(self, model_name: str, version: str, force: bool = False) -> bool:
        """
        Promote *version* to production.

        Fails (returns False) if quality_passed=False unless force=True.
        Archives the previous production version automatically.
        """
        entry = self._find(model_name, version)
        if entry is None:
            raise KeyError(f"Model {model_name!r} version {version!r} not found.")
        if not entry["quality_passed"] and not force:
            logger.error(
                "Cannot promote %s v%s — quality check failed. Use force=True to override.",
                model_name, version,
            )
            return False

        # Archive existing production
        for e in self._manifest:
            if e["name"] == model_name and e["status"] == "production":
                e["status"] = "archived"
                logger.info("Archived previous production: %s v%s", e["name"], e["version"])

        entry["status"]      = "production"
        entry["promoted_at"] = datetime.now(tz=timezone.utc).isoformat()
        self._save()
        logger.info("Promoted %s v%s → production", model_name, version)
        return True

    def archive(self, model_name: str, version: str) -> None:
        entry = self._find(model_name, version)
        if entry is None:
            raise KeyError(f"Model {model_name!r} version {version!r} not found.")
        entry["status"] = "archived"
        self._save()
        logger.info("Archived %s v%s", model_name, version)

    # ── Queries ───────────────────────────────────────────────────────────────

    def list_models(
        self, task: Optional[str] = None, status: Optional[str] = None
    ) -> list[dict[str, Any]]:
        result = self._manifest
        if task:
            result = [e for e in result if e.get("task") == task]
        if status:
            result = [e for e in result if e.get("status") == status]
        return sorted(result, key=lambda e: e.get("registered_at", ""), reverse=True)

    def get_production(self, model_name: str) -> Optional[dict[str, Any]]:
        return next(
            (e for e in self._manifest
             if e["name"] == model_name and e["status"] == "production"),
            None,
        )

    def best_staging(self, model_name: str, task: str) -> Optional[dict[str, Any]]:
        """Return the staging model with the highest quality metric."""
        candidates = [
            e for e in self._manifest
            if e["name"] == model_name
            and e["status"] == "staging"
            and e.get("quality_passed", False)
        ]
        if not candidates:
            return None

        metric_key = "val_macro_f1" if task == "event_type" else "val_f1_event"
        return max(candidates, key=lambda e: e["metrics"].get(metric_key, 0.0))

    def compare_with_production(
        self, model_name: str, version: str, task: str
    ) -> dict[str, Any]:
        """Compare candidate vs current production — returns a comparison dict."""
        candidate   = self._find(model_name, version)
        production  = self.get_production(model_name)
        metric_key  = "val_macro_f1" if task == "event_type" else "val_f1_event"

        cand_score  = candidate["metrics"].get(metric_key, 0.0) if candidate else 0.0
        prod_score  = production["metrics"].get(metric_key, 0.0) if production else 0.0
        is_better   = cand_score > prod_score

        return {
            "metric":      metric_key,
            "candidate":   {"version": version,    "score": cand_score},
            "production":  {
                "version": production["version"] if production else None,
                "score":   prod_score,
            },
            "delta":       cand_score - prod_score,
            "is_better":   is_better,
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _find(self, name: str, version: str) -> Optional[dict[str, Any]]:
        return next(
            (e for e in self._manifest if e["name"] == name and e["version"] == version),
            None,
        )

    def _quality_check(self, task: str, metrics: dict[str, Any]) -> bool:
        gates = self.thresholds.get(task, {})
        for metric_key, min_val in gates.items():
            # Config keys look like "min_val_f1_event" — strip "min_" to get "val_f1_event"
            actual_key = metric_key[4:] if metric_key.startswith("min_") else metric_key
            actual_val = metrics.get(actual_key, 0.0)
            if actual_val < min_val:
                logger.warning(
                    "Quality check FAILED: %s=%.3f < threshold %.3f",
                    actual_key, actual_val, min_val,
                )
                return False
        return True

    def _load(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        try:
            data = json.loads(self.manifest_path.read_text())
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            logger.warning("Corrupt manifest, starting fresh: %s", self.manifest_path)
            return []

    def _save(self) -> None:
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2, ensure_ascii=False)
        )
