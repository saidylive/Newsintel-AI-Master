"""Bundle resolution — turn a pinned model bundle (local dir or HF repo) into
loaded, ready-to-serve model callables.

Loading is versioned and pinned: a HF source always resolves a specific
``revision`` (never floating ``main``). Local resolution reads the same
``model_manifest.json`` written by ``scripts/publish_models.py``.
"""
from __future__ import annotations

from pathlib import Path

from newsintel_staging.extract import assemble_entities, re_mark
from newsintel_staging.extract import registry as R


def _local_bundle_dir(models_root: Path, name: str) -> Path:
    spec = R.MODEL_SPECS[name]
    onnx = Path(models_root) / spec.onnx_dir
    if (onnx / R.MANIFEST_FILENAME).exists() or onnx.exists():
        return onnx
    return Path(models_root) / spec.pytorch_dir


def _hf_bundle_dir(repo_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download
    # Fetch INT8 + tokenizer + manifest ONLY. The fp32 graph is a quantization
    # intermediate (~1.1GB/model) that serving never loads — pulling it would
    # cost ~5.5GB across the five models for nothing.
    return Path(snapshot_download(
        repo_id=repo_id, revision=revision,
        allow_patterns=["model_int8.onnx", "*.json", "*.model", "*.txt"]))


def resolve_bundle(name: str, *, models_root=None, namespace=None, revision=None) -> tuple[Path, dict]:
    """Return (bundle_dir, manifest) for a model, from a local root or HF.

    Exactly one of ``models_root`` or ``namespace`` should be given. With HF,
    ``revision`` (a published version/SHA) is required — serving never floats.
    """
    if namespace:
        # revision may be a single string (one version for all) or a per-model
        # mapping — content-hash versioning gives each model its own version.
        rev = revision.get(name) if isinstance(revision, dict) else revision
        if not rev:
            raise ValueError(f"HF source for '{name}' requires a pinned revision "
                             f"(no floating main); pass a str or {{model: revision}}")
        repo_id = f"{namespace}/{R.MODEL_SPECS[name].hf_slug}"
        bundle_dir = _hf_bundle_dir(repo_id, rev)
    elif models_root:
        bundle_dir = _local_bundle_dir(models_root, name)
    else:
        raise ValueError("provide models_root (local) or namespace+revision (HF)")
    manifest = R.load_manifest(bundle_dir)
    return bundle_dir, manifest


def build_callables(name: str, bundle_dir: Path, manifest: dict) -> dict:
    """Load a bundle into the callables the ServingPipeline needs.

    Returns a dict keyed by role, e.g. {'relevance_fn':..., 'threshold':...} or
    {'ner_fn':...} or {'re_fn':...}. ONNX/onnxruntime is imported here (lazily).
    """
    from .onnx_backend import OnnxTextModel, OnnxTokenModel
    task = manifest["task"]
    if task == "relevance":
        m = OnnxTextModel.from_bundle(bundle_dir, manifest)
        thr = (manifest.get("thresholds") or {}).get("threshold", 0.5)
        return {"relevance_fn": m.relevance_score, "threshold": float(thr)}
    if task == "event_type":
        m = OnnxTextModel.from_bundle(bundle_dir, manifest)
        return {"event_type_fn": m.event_types}
    if task == "evidence":
        m = OnnxTextModel.from_bundle(bundle_dir, manifest)
        return {"evidence_model": m}
    if task == "ner":
        m = OnnxTokenModel.from_bundle(bundle_dir, manifest)
        return {"ner_fn": lambda s, _m=m: assemble_entities(s, _m.entities(s))}
    if task == "re":
        m = OnnxTextModel.from_bundle(bundle_dir, manifest)

        def re_fn(sentence, head, tail, _m=m):
            marked = re_mark(sentence, head, tail)
            return _m.seq_relation(marked) if marked else None
        return {"re_fn": re_fn}
    raise ValueError(f"unknown task '{task}' for model '{name}'")


def load_known_entities(models_root) -> set:
    """KG entity set for validation (a data artifact, ships with serving)."""
    if not models_root:
        return set()
    kg = Path(models_root) / "kg" / "kg_triples.csv"
    if not kg.exists():
        return set()
    import csv
    ents = set()
    with open(kg, newline="") as f:
        for row in csv.DictReader(f):
            for col in ("subject", "object"):
                if row.get(col):
                    ents.add(row[col])
    return ents
