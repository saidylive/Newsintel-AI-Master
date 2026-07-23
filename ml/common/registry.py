"""Canonical import path for the model registry — the contract shared by
training, publishing, and serving.

The implementation lives in :mod:`newsintel_staging.extract.registry`. It is
re-exported here rather than moved: ``newsintel_staging`` is imported by name
from the backend, the staging notebooks, Colab, and the test suite, and
relocating it would be a wide change with no behavioural benefit. New code
should import from here; existing imports keep working unchanged.

    from ml.common.registry import MODEL_SPECS, discover, build_manifest
"""
from newsintel_staging.extract.registry import (  # noqa: F401
    DEFAULT_BASE_MODEL,
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    MODEL_SPECS,
    ModelSpec,
    ResolvedBundle,
    build_manifest,
    content_hash,
    discover,
    load_manifest,
    write_manifest,
)

# Registry key → the directory name of its module under ml/models/ and the
# human-facing component name used in the README table and model_registry.yaml.
MODULE_NAMES: dict[str, str] = {
    "relevance": "event_detection",
    "event_type": "event_classification",
    "evidence": "evidence_selection",
    "ner": "named_entity_recognition",
    "re": "relation_extraction",
}

MODULE_TO_KEY: dict[str, str] = {v: k for k, v in MODULE_NAMES.items()}

__all__ = [
    "DEFAULT_BASE_MODEL",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "MODEL_SPECS",
    "MODULE_NAMES",
    "MODULE_TO_KEY",
    "ModelSpec",
    "ResolvedBundle",
    "build_manifest",
    "content_hash",
    "discover",
    "load_manifest",
    "write_manifest",
]
