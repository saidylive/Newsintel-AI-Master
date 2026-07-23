"""Validate (or regenerate) ``model_registry.yaml`` against the code registry.

    python -m ml.publishing.validate_registry            # check, exit 1 on drift
    python -m ml.publishing.validate_registry --write    # regenerate from code

``ml/common/registry.py`` holds the machine-readable contract that training,
publishing, and serving all obey. ``model_registry.yaml`` is the human-readable
index of the same facts. This module keeps them from disagreeing: the YAML is
generated from ``MODEL_SPECS``, and CI fails if someone edits one without the
other.

Fields the code registry does not know — display names, metrics, dataset
provenance — are preserved from the existing YAML on regeneration rather than
overwritten, so hand-written prose survives.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ml.common.config import repo_root
from ml.common.registry import MODEL_SPECS, MODULE_NAMES

REGISTRY_PATH = repo_root() / "model_registry.yaml"

HEADER = """\
# NewsIntel AI — model registry
#
# GENERATED from ml/common/registry.py (MODEL_SPECS). Do not hand-edit the
# generated fields; change the ModelSpec and run:
#
#     make registry-write        # or: python -m ml.publishing.validate_registry --write
#
# `make registry` verifies this file still matches the code.
#
# The GitHub repository is the authoritative engineering codebase. The Hugging
# Face repositories below are the authoritative release locations for weights,
# tokenizers, label maps, thresholds, and model cards. No weights are tracked
# in git — see data/README.md and docs/models/model-release-process.md.
"""

# Fields that come from the code registry and are always regenerated.
GENERATED_FIELDS = (
    "registry_key", "hf_repo", "task", "stage", "summary", "base_model",
    "max_length", "input_kind", "output_kind", "apply", "labels",
    "config", "training_entrypoint", "evaluation_entrypoint",
    "module", "metrics_file",
)


def build_entry(key: str, spec, previous: dict[str, Any] | None = None) -> dict[str, Any]:
    module = MODULE_NAMES[key]
    previous = previous or {}
    entry: dict[str, Any] = {
        "display_name": previous.get("display_name") or _default_display_name(module),
        "registry_key": key,
        "hf_repo": f"saidylive/{spec.hf_slug}",
        "task": _hf_task(spec),
        "stage": spec.stage,
        "summary": spec.summary,
        "base_model": "xlm-roberta-base",
        "languages": previous.get("languages") or ["bn", "en"],
        "labels": list(spec.labels) if spec.labels else "read from config.json id2label",
        "max_length": spec.max_length,
        "input_kind": spec.input_kind,
        "output_kind": spec.output_kind,
        "apply": spec.apply,
        "module": f"ml/models/{module}/",
        "config": f"ml/configs/{module}.yaml",
        "training_entrypoint": f"ml/training/{_train_script(module)}",
        "evaluation_entrypoint": "ml/evaluation/evaluate_all.py",
        "metrics_file": f"reports/generic/{spec.metrics_file}" if spec.metrics_file else "TBD",
        # Not derivable from code — preserved across regeneration.
        "metrics": previous.get("metrics", "TBD"),
        "license": previous.get("license", "cc-by-nc-4.0"),
    }
    if spec.threshold_file:
        entry["threshold_file"] = spec.threshold_file
    return entry


def _default_display_name(module: str) -> str:
    return "NewsIntel " + {
        "event_detection": "Event Detector",
        "event_classification": "Event Classifier",
        "evidence_selection": "Evidence Selector",
        "named_entity_recognition": "Multilingual NER",
        "relation_extraction": "Relation Extractor",
    }[module]


def _train_script(module: str) -> str:
    return {
        "event_detection": "train_event_detector.py",
        "event_classification": "train_event_classifier.py",
        "evidence_selection": "train_evidence_selector.py",
        "named_entity_recognition": "train_ner.py",
        "relation_extraction": "train_relation_extractor.py",
    }[module]


def _hf_task(spec) -> str:
    return "token-classification" if spec.task == "ner" else "text-classification"


def build_registry(previous: dict[str, Any] | None = None) -> dict[str, Any]:
    prev_models = (previous or {}).get("models", {}) or {}
    models = {}
    for key, spec in MODEL_SPECS.items():
        module = MODULE_NAMES[key]
        models[module] = build_entry(key, spec, prev_models.get(module))
    return {"version": (previous or {}).get("version", 1), "models": models}


def _load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    import yaml
    return yaml.safe_load(path.read_text())


def _dump(data: dict[str, Any]) -> str:
    import yaml
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    return HEADER + "\n" + body


def check(path: Path) -> list[str]:
    """Return a list of drift descriptions. Empty means the file is current."""
    current = _load(path)
    if current is None:
        return [f"{path.name} does not exist"]
    expected = build_registry(current)
    problems: list[str] = []
    have = current.get("models", {}) or {}
    want = expected["models"]

    for name in sorted(set(want) - set(have)):
        problems.append(f"missing model entry: {name}")
    for name in sorted(set(have) - set(want)):
        problems.append(f"unknown model entry (not in MODEL_SPECS): {name}")
    for name in sorted(set(want) & set(have)):
        for field in GENERATED_FIELDS:
            if field not in want[name]:
                continue
            if have[name].get(field) != want[name][field]:
                problems.append(
                    f"{name}.{field}: yaml={have[name].get(field)!r} "
                    f"code={want[name][field]!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.publishing.validate_registry",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="regenerate the file from code")
    ap.add_argument("--path", default=str(REGISTRY_PATH))
    args = ap.parse_args(argv)

    path = Path(args.path)
    if args.write:
        data = build_registry(_load(path))
        path.write_text(_dump(data))
        print(f"wrote, {path}, {len(data['models'])} models")
        return 0

    problems = check(path)
    if problems:
        print(f"model_registry.yaml is out of date with ml/common/registry.py "
              f"({len(problems)} difference(s)):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("\nrun: python -m ml.publishing.validate_registry --write", file=sys.stderr)
        return 1
    print(f"ok, {path.name} matches ml/common/registry.py "
          f"({len(MODEL_SPECS)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
