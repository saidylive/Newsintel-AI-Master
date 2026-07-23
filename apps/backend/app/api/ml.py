"""
ML Platform API — serves model registry, evaluation reports, and confusion matrix images.

All data is read from the ml/ package artifacts on disk:
  models/registry/manifest.json   → model versions + status + metrics
  reports/metrics/*.json          → per-model evaluation reports
  reports/confusion_matrices/*.png → confusion matrix images
"""

import json
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/ml", tags=["ml-platform"])

# Project root: apps/backend/app/api/ → ../../../.. → repo root.
# Overridable so a container that mounts the app at a different depth (see
# infrastructure/docker/docker-compose.yml) can still find the artifacts.
_ROOT = Path(os.environ.get("NEWSINTEL_ROOT") or Path(__file__).resolve().parents[4])
_REGISTRY_MANIFEST = _ROOT / "models" / "registry" / "manifest.json"
_REPORTS_DIR       = _ROOT / "reports" / "metrics"
_IMAGES_DIR        = _ROOT / "reports" / "confusion_matrices"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_manifest() -> list[dict[str, Any]]:
    if not _REGISTRY_MANIFEST.exists():
        return []
    try:
        return json.loads(_REGISTRY_MANIFEST.read_text())
    except json.JSONDecodeError:
        return []


def _safe_read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/models")
def list_models() -> list[dict[str, Any]]:
    """List all model versions in the registry (newest first)."""
    return sorted(
        _load_manifest(),
        key=lambda e: e.get("registered_at", ""),
        reverse=True,
    )


@router.get("/models/production")
def list_production_models() -> list[dict[str, Any]]:
    """Return only the current production models."""
    return [m for m in _load_manifest() if m.get("status") == "production"]


@router.get("/models/{model_name}")
def get_model(model_name: str) -> list[dict[str, Any]]:
    """All versions of a specific model, newest first."""
    versions = [m for m in _load_manifest() if m.get("name") == model_name]
    if not versions:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    return sorted(versions, key=lambda e: e.get("registered_at", ""), reverse=True)


@router.get("/reports")
def list_reports() -> list[dict[str, Any]]:
    """List all evaluation report files, newest first."""
    if not _REPORTS_DIR.exists():
        return []
    reports = []
    for path in sorted(_REPORTS_DIR.glob("*_eval.json"), reverse=True):
        data = _safe_read_json(path)
        if data:
            reports.append({"filename": path.name, **data})
    return reports


@router.get("/reports/{model_name}/{version}")
def get_report(model_name: str, version: str) -> dict[str, Any]:
    """Full evaluation report for a specific model version."""
    fname = f"{model_name}_{version}_eval.json"
    path  = _REPORTS_DIR / fname
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Report not found: {fname}")
    data = _safe_read_json(path)
    if data is None:
        raise HTTPException(status_code=500, detail="Failed to parse report JSON")
    return data


@router.get("/images/{filename}")
def get_confusion_matrix(filename: str) -> FileResponse:
    """Serve a confusion matrix PNG image."""
    if not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Only .png files served here")
    path = _IMAGES_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
    return FileResponse(path, media_type="image/png")


@router.get("/summary")
def get_ml_summary() -> dict[str, Any]:
    """Dashboard summary: production model count + top-level metrics."""
    manifest = _load_manifest()
    production = [m for m in manifest if m.get("status") == "production"]
    staging    = [m for m in manifest if m.get("status") == "staging"]
    archived   = [m for m in manifest if m.get("status") == "archived"]

    summary: dict[str, Any] = {
        "total_versions": len(manifest),
        "production_count": len(production),
        "staging_count": len(staging),
        "archived_count": len(archived),
        "production_models": [],
    }

    for m in production:
        metrics = m.get("metrics", {})
        summary["production_models"].append({
            "name":    m["name"],
            "version": m["version"],
            "task":    m.get("task"),
            "model_type": m.get("model_type"),
            "registered_at": m.get("registered_at"),
            "promoted_at":   m.get("promoted_at"),
            "key_metrics": {
                k: round(float(v), 4)
                for k, v in metrics.items()
                if isinstance(v, (int, float)) and k.startswith(("val_", "cv_", "accuracy", "macro_f1"))
            },
        })

    return summary
