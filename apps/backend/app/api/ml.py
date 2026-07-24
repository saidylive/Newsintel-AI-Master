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

# The git checkout root — apps/backend/app/api/ → ../../../.. . This is where
# committed artifacts (model_registry.yaml) always live, regardless of where the
# heavy data is mounted.
_CHECKOUT_ROOT = Path(__file__).resolve().parents[4]

# Project root for the heavy artifacts. Overridable so a container (or a Drive
# mount holding the checkpoints and full reports) can point elsewhere.
_ROOT = Path(os.environ.get("NEWSINTEL_ROOT") or _CHECKOUT_ROOT)

# The five published models. Committed, so this works from a clean clone.
_REGISTRY_YAML = _CHECKOUT_ROOT / "model_registry.yaml"

# Legacy scikit-learn platform artifacts (superseded; git-ignored, so absent in
# a clean clone). Kept for backward compatibility of the older endpoints.
_REGISTRY_MANIFEST = _ROOT / "models" / "registry" / "manifest.json"
_REPORTS_DIR       = _ROOT / "reports" / "metrics"
_IMAGES_DIR        = _ROOT / "reports" / "confusion_matrices"

# Full per-model evaluation detail (per-label CSVs, richer JSON). Git-ignored —
# present locally or on the training Drive, absent in a clone. Try both roots.
_GENERIC_REPORT_DIRS = [_ROOT / "reports" / "generic", _CHECKOUT_ROOT / "reports" / "generic"]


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


# ── Published models (the five distilled XLM-R models) ────────────────────────

def _load_registry() -> dict[str, Any]:
    """Parse model_registry.yaml (the source of truth for the five models)."""
    if not _REGISTRY_YAML.exists():
        return {}
    try:
        import yaml
        return yaml.safe_load(_REGISTRY_YAML.read_text()) or {}
    except Exception:
        return {}


def _stage_order(stage: str) -> int:
    """Sort key from a stage string like '4 · entities (11 types)' → 4."""
    head = (stage or "").strip().split()[0] if stage else ""
    return int(head) if head.isdigit() else 99


def _find_generic_report(filename: str) -> Optional[Path]:
    for d in _GENERIC_REPORT_DIRS:
        p = d / filename
        if p.exists():
            return p
    return None


def _per_label_from_csv(filename: str) -> Optional[list[dict[str, Any]]]:
    """Read a per-label / per-relation metrics CSV into rows, best effort.

    These files are git-ignored, so this returns None in a clean clone — the
    headline metrics from the registry still render; only the drill-down is
    absent.
    """
    path = _find_generic_report(filename)
    if path is None:
        return None
    import csv

    rows: list[dict[str, Any]] = []
    try:
        with path.open(newline="") as fh:
            for raw in csv.DictReader(fh):
                # First column is unnamed (the label); normalise its key to "label".
                label = raw.get("") or raw.get("label") or next(iter(raw.values()), "")
                if label in ("accuracy", "macro avg", "weighted avg"):
                    continue

                def num(*keys: str) -> Optional[float]:
                    for k in keys:
                        v = raw.get(k)
                        if v not in (None, ""):
                            try:
                                return round(float(v), 4)
                            except ValueError:
                                return None
                    return None

                rows.append({
                    "label": label,
                    "precision": num("precision"),
                    "recall": num("recall"),
                    "f1": num("f1", "f1-score"),
                    "support": num("support", "number"),
                })
    except Exception:
        return None
    return rows or None


def _detail_for(module: str, metrics_file: str) -> dict[str, Any]:
    """Optional drill-down for a model, from its git-ignored generic reports."""
    detail: dict[str, Any] = {}
    if module == "named_entity_recognition":
        pl = _per_label_from_csv("ner_per_label_metrics.csv")
        if pl:
            detail["per_label"] = pl
    elif module == "relation_extraction":
        pl = _per_label_from_csv("re_per_relation_metrics.csv")
        if pl:
            detail["per_label"] = pl

    # The metrics JSON itself sometimes carries richer structure (evidence
    # ranking-by-source, event_type is_event, …). Surface it when present.
    if metrics_file:
        full = _find_generic_report(metrics_file)
        if full:
            data = _safe_read_json(full)
            if data:
                detail["full"] = data
    return detail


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


@router.get("/published")
def list_published_models() -> dict[str, Any]:
    """The five published XLM-R models, from model_registry.yaml.

    This is the current, authoritative model set (the ONNX bundles on Hugging
    Face). The registry is committed, so this works from a clean clone; per-label
    drill-downs are enriched from the git-ignored reports/generic/ when present.

    Distinct from the older /models and /reports endpoints, which serve the
    superseded scikit-learn platform.
    """
    reg = _load_registry()
    models_block = reg.get("models", {}) or {}

    models: list[dict[str, Any]] = []
    for module, entry in models_block.items():
        metrics = entry.get("metrics")
        # A bare "TBD" string means unmeasured; expose an empty dict instead.
        metrics = metrics if isinstance(metrics, dict) else {}
        note = metrics.pop("note", None) if isinstance(metrics, dict) else None

        detail = _detail_for(module, entry.get("metrics_file", "").split("/")[-1])

        # NER/RE declare labels as None in the code registry (they are learned),
        # so the YAML carries the sentinel string "read from config.json
        # id2label". Surface the real taxonomy from the per-label report when it
        # is available, so the UI shows entity/relation types rather than an
        # internal placeholder. Falls back to the sentinel in a clean clone.
        labels = entry.get("labels")
        if isinstance(labels, str) and detail.get("per_label"):
            derived = [row["label"] for row in detail["per_label"] if row.get("label")]
            if derived:
                labels = derived

        models.append({
            "module": module,
            "registry_key": entry.get("registry_key"),
            "display_name": entry.get("display_name"),
            "hf_repo": entry.get("hf_repo"),
            "hf_url": f"https://huggingface.co/{entry['hf_repo']}" if entry.get("hf_repo") else None,
            "task": entry.get("task"),
            "stage": entry.get("stage"),
            "summary": entry.get("summary"),
            "languages": entry.get("languages", []),
            "base_model": entry.get("base_model"),
            "labels": labels,
            "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            "metrics_note": note,
            "thresholds": entry.get("published_thresholds"),
            "published_version": entry.get("published_version"),
            "published_utc": entry.get("published_utc"),
            "config": entry.get("config"),
            "training_entrypoint": entry.get("training_entrypoint"),
            "detail": detail,
        })

    models.sort(key=lambda m: _stage_order(m.get("stage", "")))
    return {
        "registry_version": reg.get("version"),
        "count": len(models),
        # Silver-label provenance is a first-class field so the UI can never
        # present these as gold-standard numbers.
        "labels_are": "silver (LLM-teacher agreement, not human gold)",
        "models": models,
    }
