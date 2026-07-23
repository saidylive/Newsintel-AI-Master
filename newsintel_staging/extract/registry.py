"""Model registry — the artifact-bundle contract shared by publishing and serving.

Each trained model ships as a *self-describing bundle*: the ONNX graph(s), the
tokenizer, any thresholds, and a ``model_manifest.json`` that tells a serving
process everything it needs to use the model **without** the training code —
task, labels, thresholds, max_length, and how to turn logits into a decision.

``ModelSpec`` declares where each model's artifacts live and how it behaves;
``discover`` resolves what's actually on disk; ``build_manifest`` produces the
manifest; ``load_manifest`` reads it back (serving side). Pure stdlib.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST_SCHEMA_VERSION = "1.0"
MANIFEST_FILENAME = "model_manifest.json"
DEFAULT_BASE_MODEL = "xlm-roberta-base"


@dataclass(frozen=True)
class ModelSpec:
    """Declares one model's artifact layout + inference contract.

    Paths are relative to ``models/generic``. ``labels=None`` means read them
    from the model's ``config.json`` ``id2label`` (NER/RE, where the label set
    is learned). ``threshold_file`` is relative to ``models/generic`` too.
    """
    name: str
    task: str                     # relevance | event_type | evidence | ner | re
    pytorch_dir: str
    onnx_dir: str
    max_length: int
    input_kind: str               # "text" | "text-pair" | "tokens"
    output_kind: str              # softmax-binary | sigmoid-multilabel | softmax-pair | token-tags | sequence-cls
    apply: str                    # human-readable decision rule
    hf_slug: str                  # HF repo name suffix → f"{namespace}/{hf_slug}"
    labels: tuple[str, ...] | None = None
    threshold_file: str | None = None
    stage: str = ""               # where it sits in the inference chain
    metrics_file: str = ""        # filename under reports/generic/ (written by the notebook)
    summary: str = ""             # one-line description for the model card


# The 5 distilled models. KG (kg_triples.csv) + gazetteer are data artifacts,
# not HF models — they ship with the serving package, not the registry.
MODEL_SPECS: dict[str, ModelSpec] = {
    "relevance": ModelSpec(
        name="relevance", task="relevance",
        pytorch_dir="relevance/xlmr_relevance", onnx_dir="relevance/xlmr_relevance_onnx",
        max_length=256, input_kind="text", output_kind="softmax-binary",
        apply="p = softmax(logits)[1]; relevant = p >= thresholds['threshold']",
        hf_slug="newsintel-relevance", labels=("not_relevant", "relevant"),
        metrics_file="relevance_metrics.json",
        summary="Binary relevance gate: does this document describe a real-world public-safety event?",
        threshold_file="relevance/xlmr_relevance/relevance_threshold.json",
        stage="1 · gate — keep/drop"),
    "event_type": ModelSpec(
        name="event_type", task="event_type",
        pytorch_dir="event_type/xlmr_event_type", onnx_dir="event_type/xlmr_event_type_onnx",
        max_length=256, input_kind="text", output_kind="sigmoid-multilabel",
        apply="p = sigmoid(logits); fired[i] = p[i] >= thresholds[labels[i]]",
        hf_slug="newsintel-event-type", labels=("accident", "disaster", "crime"),
        metrics_file="event_type_metrics.json",
        summary="Multi-label event-type router: accident / disaster / crime (a document may fire several).",
        threshold_file="event_type/xlmr_event_type/event_type_thresholds.json",
        stage="2 · router — accident/disaster/crime"),
    "evidence": ModelSpec(
        name="evidence", task="evidence",
        pytorch_dir="evidence/evidence_selector", onnx_dir="evidence/evidence_onnx",
        max_length=192, input_kind="text-pair", output_kind="softmax-pair",
        apply="score = softmax(logits)[1] over (condition, sentence); rank top-k",
        hf_slug="newsintel-evidence", labels=("not_evidence", "evidence"),
        metrics_file="evidence_metrics.json",
        summary="Target-conditioned evidence selector: scores (target, sentence) pairs to rank supporting sentences.",
        stage="3 · target-conditioned sentence selection"),
    "ner": ModelSpec(
        name="ner", task="ner",
        pytorch_dir="ner/xlmr_generic_ner", onnx_dir="ner/xlmr_generic_ner_onnx",
        max_length=256, input_kind="tokens", output_kind="token-tags",
        apply="argmax per token; aggregation_strategy='first'; BIO from id2label",
        hf_slug="newsintel-ner", labels=None,
        metrics_file="ner_test_metrics.json",
        summary="Multilingual NER for public-safety reporting (person, org, location, vehicle, crime/disaster type, \u2026).",
        # 11 entity types → 23 BIO tags, defined in ml/preprocessing/prepare_ner_dataset.py.
        # NOT the 13-type LLM-teacher schema in newsintel_staging/kg/ner_schema.py —
        # the distilled model never learned that one.
        stage="4 · entities (11 types)"),
    "re": ModelSpec(
        name="re", task="re",
        pytorch_dir="re/xlmr_generic_re", onnx_dir="re/xlmr_generic_re_onnx",
        max_length=256, input_kind="text", output_kind="sequence-cls",
        apply="mark head/tail [E1]/[E2]; relation = id2label[argmax(softmax(logits))]",
        hf_slug="newsintel-re", labels=None,
        metrics_file="re_test_metrics.json",
        summary="Relation extraction over [E1]/[E2]-marked sentences (OCCURRED_IN, HAS_DEATH_COUNT, \u2026).",
        stage="5 · relations (19 types)"),
}


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _labels_from_config(pytorch_dir: Path) -> list[str] | None:
    cfg = _read_json(pytorch_dir / "config.json") or {}
    id2label = cfg.get("id2label")
    if not id2label:
        return None
    # id2label keys are strings ("0","1",…); order by int
    return [id2label[k] for k in sorted(id2label, key=lambda x: int(x))]


def _base_model(pytorch_dir: Path) -> str:
    cfg = _read_json(pytorch_dir / "config.json") or {}
    return cfg.get("_name_or_path") or cfg.get("model_type") and DEFAULT_BASE_MODEL or DEFAULT_BASE_MODEL


@dataclass
class ResolvedBundle:
    spec: ModelSpec
    root: Path
    onnx_dir: Path | None
    onnx_int8: Path | None
    onnx_fp32: Path | None
    tokenizer_dir: Path | None
    threshold_path: Path | None
    thresholds: dict | None
    labels: list[str] | None
    base_model: str
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (self.onnx_int8 or self.onnx_fp32) is not None and self.tokenizer_dir is not None


def discover(models_root: Path, spec: ModelSpec) -> ResolvedBundle:
    """Resolve what actually exists on disk for one model spec."""
    root = Path(models_root)
    pytorch_dir = root / spec.pytorch_dir
    onnx_dir = root / spec.onnx_dir
    warnings: list[str] = []

    int8 = fp32 = None
    tok_dir = None
    if onnx_dir.exists():
        for cand in ("model_int8.onnx", "model.quant.onnx"):
            if (onnx_dir / cand).exists():
                int8 = onnx_dir / cand
                break
        if (onnx_dir / "model.onnx").exists():
            fp32 = onnx_dir / "model.onnx"
        if (onnx_dir / "tokenizer_config.json").exists() or (onnx_dir / "tokenizer.json").exists():
            tok_dir = onnx_dir
    else:
        warnings.append(f"onnx dir missing: {onnx_dir}")

    # tokenizer falls back to the pytorch dir if the onnx dir didn't carry one
    if tok_dir is None and pytorch_dir.exists() and (
            (pytorch_dir / "tokenizer_config.json").exists() or (pytorch_dir / "tokenizer.json").exists()):
        tok_dir = pytorch_dir
    if tok_dir is None:
        warnings.append("no tokenizer found (onnx dir or pytorch dir)")
    if int8 is None and fp32 is None:
        warnings.append("no ONNX graph found (run the notebook's export cell)")

    thr_path = (root / spec.threshold_file) if spec.threshold_file else None
    thresholds = _read_json(thr_path) if thr_path and thr_path.exists() else None
    if spec.threshold_file and thresholds is None:
        warnings.append(f"threshold file missing: {thr_path}")

    labels = list(spec.labels) if spec.labels else _labels_from_config(pytorch_dir)
    if labels is None:
        warnings.append("labels unresolved (no explicit labels and no config.json id2label)")

    return ResolvedBundle(
        spec=spec, root=root, onnx_dir=onnx_dir if onnx_dir.exists() else None,
        onnx_int8=int8, onnx_fp32=fp32, tokenizer_dir=tok_dir,
        threshold_path=thr_path if (thr_path and thr_path.exists()) else None,
        thresholds=thresholds, labels=labels,
        base_model=_base_model(pytorch_dir) if pytorch_dir.exists() else DEFAULT_BASE_MODEL,
        warnings=warnings)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def build_manifest(bundle: ResolvedBundle, *, version: str, repo_id: str,
                   created_utc: str, metrics: dict | None = None) -> dict:
    """Assemble the self-describing manifest for a resolved bundle."""
    spec = bundle.spec
    artifacts = {}
    if bundle.onnx_int8:
        artifacts["onnx_int8"] = bundle.onnx_int8.name
    if bundle.onnx_fp32:
        artifacts["onnx_fp32"] = bundle.onnx_fp32.name
    artifacts["tokenizer"] = "."
    if bundle.threshold_path:
        artifacts["thresholds"] = bundle.threshold_path.name
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "name": spec.name,
        "task": spec.task,
        "stage": spec.stage,
        "version": version,
        "repo_id": repo_id,
        "base_model": bundle.base_model,
        "labels": bundle.labels,
        "thresholds": bundle.thresholds,
        "max_length": spec.max_length,
        "input": {"kind": spec.input_kind},
        "output": {"kind": spec.output_kind, "apply": spec.apply},
        "artifacts": artifacts,
        "metrics": metrics or {},
        "created_utc": created_utc,
    }


def write_manifest(bundle_dir: Path, manifest: dict) -> Path:
    out = Path(bundle_dir) / MANIFEST_FILENAME
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return out


def load_manifest(path: Path) -> dict:
    """Read a manifest (file or bundle dir). Serving side entry point."""
    p = Path(path)
    if p.is_dir():
        p = p / MANIFEST_FILENAME
    manifest = json.loads(p.read_text())
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"manifest schema {manifest.get('schema_version')} "
                         f"!= supported {MANIFEST_SCHEMA_VERSION} ({p})")
    return manifest


# --------------------------------------------------------------------------- #
# Versioning
# --------------------------------------------------------------------------- #


def content_hash(paths: list[Path], length: int = 12) -> str:
    """Deterministic version from artifact bytes — the fallback when there's no
    git SHA (e.g. the repo lives on Drive, not a git checkout)."""
    h = hashlib.sha256()
    # Drop Nones BEFORE sorting — a bundle may legitimately carry only INT8 (the
    # fp32 graph is a quantization intermediate serving never loads), and sorting
    # on a missing path would crash the publisher.
    present = sorted((Path(p) for p in paths if p), key=lambda x: x.name)
    for p in present:
        if p.exists():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return "c" + h.hexdigest()[:length]     # 'c' prefix = content hash, not a git sha
