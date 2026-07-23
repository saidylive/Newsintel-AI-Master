#!/usr/bin/env python3
"""
Evaluate the production models against a saved test split.

Usage
-----
  # Evaluate all production models
  python ml/legacy_sklearn/scripts/evaluate_all.py

  # Evaluate a specific version
  python ml/legacy_sklearn/scripts/evaluate_all.py --model binary_relevance --version v20240101_120000

  # Use a custom config
  python ml/legacy_sklearn/scripts/evaluate_all.py --config ml/legacy_sklearn/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
import pandas as pd

from ml.legacy_sklearn.evaluation.evaluate import BinaryEvaluator, EventTypeEvaluator
from ml.legacy_sklearn.registry.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate_all")


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def resolve(root: Path, rel: str) -> Path:
    return (root / rel).resolve()


def _find_test_split(dataset_dir: Path, model_name: str, version: str) -> Path | None:
    """Locate the test.parquet for a given version under dataset_dir."""
    candidate = dataset_dir / version / "test.parquet"
    if candidate.exists():
        return candidate
    # Fallback: newest test split in any version folder
    splits = sorted(dataset_dir.glob("*/test.parquet"), key=lambda p: p.parent.name)
    return splits[-1] if splits else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NewsIntel classifiers")
    parser.add_argument("--config",  default="ml/legacy_sklearn/config.yaml")
    parser.add_argument("--model",   default=None, help="Model name to evaluate (optional)")
    parser.add_argument("--version", default=None, help="Model version (default: production)")
    args = parser.parse_args()

    cfg_path = resolve(ROOT, args.config)
    cfg      = load_config(cfg_path)
    reg_cfg  = cfg["registry"]
    eval_cfg = cfg.get("evaluation", {})
    data_cfg = cfg["data"]

    registry_dir = resolve(ROOT, reg_cfg["path"])
    reports_dir  = resolve(ROOT, eval_cfg.get("reports_dir", "reports"))
    dataset_dir  = resolve(ROOT, data_cfg["dataset_output_dir"])

    registry = ModelRegistry(registry_dir=registry_dir)

    all_results = []

    # ── Determine which models to evaluate ───────────────────────────────────
    if args.model and args.version:
        targets = [(args.model, args.version)]
    elif args.model:
        prod = registry.get_production(args.model)
        if prod is None:
            logger.error("No production model found for %s", args.model)
            return 1
        targets = [(args.model, prod["version"])]
    else:
        production = registry.list_models(status="production")
        targets    = [(m["name"], m["version"]) for m in production]

    if not targets:
        logger.warning("No models to evaluate — run train_all.py first.")
        return 0

    for model_name, version in targets:
        model_dir = registry_dir / model_name / version
        if not model_dir.exists():
            logger.warning("Model directory not found: %s", model_dir)
            continue

        test_path = _find_test_split(dataset_dir, model_name, version)
        if test_path is None:
            logger.warning("No test split found for %s v%s — skipping.", model_name, version)
            continue

        test_df = pd.read_parquet(test_path)
        logger.info("Evaluating %s v%s on %d test samples", model_name, version, len(test_df))

        # Binary or multiclass?
        if "label" in test_df.columns:
            ev = BinaryEvaluator(model_dir=model_dir, reports_dir=reports_dir)
            m  = ev.evaluate(test_df, threshold=eval_cfg.get("threshold", 0.5))
        elif "event_type" in test_df.columns:
            ev = EventTypeEvaluator(model_dir=model_dir, reports_dir=reports_dir)
            m  = ev.evaluate(test_df)
        else:
            logger.warning("Unknown label column in test split — skipping %s", model_name)
            continue

        all_results.append({"model": model_name, "version": version, **m})

    # ── Print summary ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)
    for r in all_results:
        logger.info(
            "%-20s  v=%-25s  accuracy=%.3f  macro_f1=%.3f",
            r["model"], r["version"],
            r.get("accuracy", 0),
            r.get("macro_f1", 0),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
