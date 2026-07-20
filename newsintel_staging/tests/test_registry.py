"""Tests for newsintel_staging.extract.registry — the artifact-bundle contract.

Builds synthetic model dirs (no real ONNX / torch) and checks discovery,
manifest assembly, round-trip, and versioning.
"""
from __future__ import annotations

import json

import pytest

from newsintel_staging.extract import registry as R


def _make_model(root, spec, *, labels_in_config=None, thresholds=None,
                with_int8=True, with_fp32=True, with_tokenizer=True):
    """Lay down a fake bundle on disk matching a ModelSpec's layout."""
    onnx = root / spec.onnx_dir
    onnx.mkdir(parents=True, exist_ok=True)
    if with_int8:
        (onnx / "model_int8.onnx").write_bytes(b"\x00int8")
    if with_fp32:
        (onnx / "model.onnx").write_bytes(b"\x00fp32")
    if with_tokenizer:
        (onnx / "tokenizer_config.json").write_text("{}")
    pt = root / spec.pytorch_dir
    pt.mkdir(parents=True, exist_ok=True)
    cfg = {"_name_or_path": "xlm-roberta-base"}
    if labels_in_config:
        cfg["id2label"] = {str(i): l for i, l in enumerate(labels_in_config)}
    (pt / "config.json").write_text(json.dumps(cfg))
    (pt / "tokenizer_config.json").write_text("{}")
    if thresholds is not None and spec.threshold_file:
        thr = root / spec.threshold_file
        thr.parent.mkdir(parents=True, exist_ok=True)
        thr.write_text(json.dumps(thresholds))


def test_specs_cover_five_models():
    assert set(R.MODEL_SPECS) == {"relevance", "event_type", "evidence", "ner", "re"}


def test_discover_event_type_reads_thresholds(tmp_path):
    spec = R.MODEL_SPECS["event_type"]
    _make_model(tmp_path, spec, thresholds={"accident": 0.5, "disaster": 0.4, "crime": 0.6})
    b = R.discover(tmp_path, spec)
    assert b.ok and not b.warnings
    assert b.onnx_int8.name == "model_int8.onnx" and b.onnx_fp32.name == "model.onnx"
    assert b.labels == ["accident", "disaster", "crime"]
    assert b.thresholds == {"accident": 0.5, "disaster": 0.4, "crime": 0.6}


def test_discover_ner_labels_from_config(tmp_path):
    spec = R.MODEL_SPECS["ner"]
    _make_model(tmp_path, spec, labels_in_config=["O", "B-LOC", "I-LOC"])
    b = R.discover(tmp_path, spec)
    assert b.labels == ["O", "B-LOC", "I-LOC"]     # learned labels via id2label


def test_discover_flags_missing_onnx(tmp_path):
    spec = R.MODEL_SPECS["relevance"]
    _make_model(tmp_path, spec, thresholds={"threshold": 0.1}, with_int8=False, with_fp32=False)
    b = R.discover(tmp_path, spec)
    assert not b.ok
    assert any("ONNX" in w for w in b.warnings)


def test_build_and_load_manifest_roundtrip(tmp_path):
    spec = R.MODEL_SPECS["relevance"]
    _make_model(tmp_path, spec, thresholds={"threshold": 0.098})
    b = R.discover(tmp_path, spec)
    manifest = R.build_manifest(b, version="abc123", repo_id="me/newsintel-relevance",
                                created_utc="2026-07-18T00:00:00+00:00",
                                metrics={"roc_auc": 0.957})
    assert manifest["schema_version"] == R.MANIFEST_SCHEMA_VERSION
    assert manifest["task"] == "relevance" and manifest["version"] == "abc123"
    assert manifest["thresholds"] == {"threshold": 0.098}
    assert manifest["artifacts"]["onnx_int8"] == "model_int8.onnx"
    assert manifest["metrics"]["roc_auc"] == 0.957

    bundle_dir = b.onnx_dir
    R.write_manifest(bundle_dir, manifest)
    loaded = R.load_manifest(bundle_dir)             # load from a dir
    assert loaded == manifest
    assert R.load_manifest(bundle_dir / R.MANIFEST_FILENAME) == manifest   # and from a file


def test_load_manifest_rejects_wrong_schema(tmp_path):
    p = tmp_path / R.MANIFEST_FILENAME
    p.write_text(json.dumps({"schema_version": "9.9", "name": "x"}))
    with pytest.raises(ValueError, match="schema"):
        R.load_manifest(p)


def test_content_hash_is_deterministic_and_content_sensitive(tmp_path):
    a = tmp_path / "model_int8.onnx"
    a.write_bytes(b"weights-v1")
    h1 = R.content_hash([a])
    h2 = R.content_hash([a])
    assert h1 == h2 and h1.startswith("c")
    a.write_bytes(b"weights-v2")
    assert R.content_hash([a]) != h1                # changed bytes → new version


# --------------------------------------------------------------------------- #
# model cards
# --------------------------------------------------------------------------- #

def _manifest(task="relevance"):
    spec = R.MODEL_SPECS[task]
    return {"schema_version": R.MANIFEST_SCHEMA_VERSION, "name": task, "task": task,
            "stage": spec.stage, "version": "abc123", "repo_id": f"me/{spec.hf_slug}",
            "base_model": "xlm-roberta-base", "labels": list(spec.labels or ["O"]),
            "thresholds": {"threshold": 0.098}, "max_length": spec.max_length,
            "input": {"kind": spec.input_kind},
            "output": {"kind": spec.output_kind, "apply": spec.apply},
            "artifacts": {}, "metrics": {}, "created_utc": "2026-07-20T00:00:00+00:00"}


def test_model_card_has_valid_frontmatter_and_license():
    from newsintel_staging.extract import model_card as MC
    card = MC.build_card(_manifest(), repo_id="me/newsintel-relevance",
                         metrics={"f1": 0.917, "roc_auc": 0.957},
                         spec=R.MODEL_SPECS["relevance"])
    assert card.startswith("---\n")
    fm = card.split("---")[1]
    for key in ("license: cc-by-nc-4.0", "language:", "base_model:", "pipeline_tag:"):
        assert key in fm, f"missing frontmatter: {key}"
    assert "0.917" in card and "0.957" in card          # real metrics rendered
    assert "NonCommercial" in card or "non-commercial" in card
    assert "silver" in card.lower()                     # provenance disclosed
    assert "Limitations" in card


def test_model_card_never_invents_metrics():
    from newsintel_staging.extract import model_card as MC
    card = MC.build_card(_manifest(), repo_id="me/newsintel-relevance", metrics=None,
                         spec=R.MODEL_SPECS["relevance"])
    assert "No metrics report was available" in card
    assert "| F1 |" not in card                          # no fabricated table


def test_model_card_all_five_tasks_render():
    from newsintel_staging.extract import model_card as MC
    for name, spec in R.MODEL_SPECS.items():
        card = MC.build_card(_manifest(name), repo_id=f"me/{spec.hf_slug}",
                             metrics=None, spec=spec)
        assert card.startswith("---\n") and f"# {spec.hf_slug}" in card
        assert MC._PIPELINE_TAG[name] in card


def test_load_metrics_missing_file_is_none(tmp_path):
    from newsintel_staging.extract import model_card as MC
    assert MC.load_metrics(tmp_path, R.MODEL_SPECS["ner"]) is None


def test_content_hash_tolerates_missing_paths(tmp_path):
    """A bundle may carry only INT8 (fp32 is a quantization intermediate that
    serving never loads) — content_hash must not crash on the None."""
    a = tmp_path / "model_int8.onnx"
    a.write_bytes(b"int8-weights")
    h = R.content_hash([a, None])                  # fp32 absent
    assert h.startswith("c") and h == R.content_hash([None, a])
    assert R.content_hash([None, None]).startswith("c")
