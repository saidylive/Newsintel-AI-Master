#!/usr/bin/env python3
"""
Train all NewsIntel ML classifiers from staging pipeline outputs.

Usage
-----
  # Train with default config
  python ml/legacy_sklearn/scripts/train_all.py

  # Override config path
  python ml/legacy_sklearn/scripts/train_all.py --config ml/legacy_sklearn/config.yaml

  # Skip event-type training (e.g. not enough Pass-2 data yet)
  python ml/legacy_sklearn/scripts/train_all.py --skip-event-type

  # Force promote even if quality thresholds not met
  python ml/legacy_sklearn/scripts/train_all.py --force-promote

Steps
-----
  1. Load config
  2. Build binary dataset  (Pass-1 labels + article text)
  3. Build event-type dataset  (Pass-2 labels + article text)
  4. Stratified train/val/test split
  5. Train binary relevance classifier
  6. Train event-type classifier
  7. Evaluate both on held-out test set
  8. Register in local model registry
  9. Promote to production if quality passed
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from ml.legacy_sklearn.data.dataset_builder import DatasetBuilder
from ml.legacy_sklearn.data.splitter import DatasetSplitter
from ml.legacy_sklearn.evaluation.evaluate import BinaryEvaluator, EventTypeEvaluator
from ml.legacy_sklearn.registry.model_registry import ModelRegistry
from ml.legacy_sklearn.training.train_binary import BinaryRelevanceTrainer
from ml.legacy_sklearn.training.train_event_type import EventTypeTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_all")


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def resolve(root: Path, rel: str) -> Path:
    """Resolve a config path relative to project root."""
    return (root / rel).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train all NewsIntel classifiers")
    parser.add_argument("--config", default="ml/legacy_sklearn/config.yaml",
                        help="Training config YAML (default: ml/legacy_sklearn/config.yaml)")
    parser.add_argument("--skip-binary",     action="store_true",
                        help="Skip binary relevance training")
    parser.add_argument("--skip-event-type", action="store_true",
                        help="Skip event-type training")
    parser.add_argument("--force-promote",   action="store_true",
                        help="Promote to production even if quality thresholds not met")
    parser.add_argument("--version",         default=None,
                        help="Version tag (default: auto timestamp)")
    args = parser.parse_args()

    cfg_path = resolve(ROOT, args.config)
    if not cfg_path.exists():
        logger.error("Config file not found: %s", cfg_path)
        return 1

    cfg = load_config(cfg_path)
    data_cfg = cfg["data"]
    split_cfg = data_cfg["splits"]
    reg_cfg   = cfg["registry"]
    eval_cfg  = cfg.get("evaluation", {})

    # ── Paths ─────────────────────────────────────────────────────────────────
    registry_dir = resolve(ROOT, reg_cfg["path"])
    reports_dir  = resolve(ROOT, eval_cfg.get("reports_dir", "reports"))
    dataset_dir  = resolve(ROOT, data_cfg["dataset_output_dir"])

    # ── Registry & splitter ───────────────────────────────────────────────────
    registry = ModelRegistry(
        registry_dir=registry_dir,
        thresholds=_flatten_thresholds(reg_cfg.get("quality_thresholds", {})),
    )
    splitter = DatasetSplitter(
        output_dir=dataset_dir,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        random_seed=split_cfg["random_seed"],
    )

    # ── Dataset builder ───────────────────────────────────────────────────────
    builder = DatasetBuilder(
        articles_path=resolve(ROOT, data_cfg["articles_path"]),
        pass1_path=resolve(ROOT, data_cfg["pass1_path"]),
        pass2_accident_path=_opt(ROOT, data_cfg, "pass2_accident_path"),
        pass2_disaster_path=_opt(ROOT, data_cfg, "pass2_disaster_path"),
        pass2_crop_path=_opt(ROOT, data_cfg, "pass2_crop_path"),
        pass2_crime_path=_opt(ROOT, data_cfg, "pass2_crime_path"),
    )

    all_metrics: dict[str, dict] = {}

    # ═════════════════════════════════════════════════════════════════════════
    # Binary relevance
    # ═════════════════════════════════════════════════════════════════════════
    if not args.skip_binary:
        logger.info("=" * 60)
        logger.info("BINARY RELEVANCE CLASSIFIER")
        logger.info("=" * 60)
        try:
            binary_df, binary_stats = builder.build_binary_dataset()
            logger.info("Dataset built:\n%s", binary_stats)

            train_df, val_df, test_df, split_meta = splitter.split(
                binary_df, label_column="label", version=args.version
            )
            bin_version = split_meta.version

            trainer = BinaryRelevanceTrainer(
                cfg=cfg["binary_classifier"],
                registry_dir=registry_dir,
            )
            train_metrics = trainer.train(train_df, val_df, version=bin_version)

            evaluator = BinaryEvaluator(
                model_dir=registry_dir / cfg["binary_classifier"]["name"] / bin_version,
                reports_dir=reports_dir,
            )
            test_metrics = evaluator.evaluate(
                test_df, threshold=eval_cfg.get("threshold", 0.5)
            )
            all_metrics["binary_relevance"] = test_metrics

            entry = registry.register(
                model_name=cfg["binary_classifier"]["name"],
                version=bin_version,
                task="binary_relevance",
                metrics={**train_metrics, **test_metrics},
                model_type=cfg["binary_classifier"].get("model_type", "logistic_regression"),
                dataset_version=split_meta.version,
            )
            if entry["quality_passed"] or args.force_promote:
                registry.promote(cfg["binary_classifier"]["name"], bin_version,
                                 force=args.force_promote)
            else:
                logger.warning("Binary model not promoted — quality thresholds not met.")

        except FileNotFoundError as exc:
            logger.error("Binary training skipped — missing file: %s", exc)

    # ═════════════════════════════════════════════════════════════════════════
    # Event type
    # ═════════════════════════════════════════════════════════════════════════
    if not args.skip_event_type:
        logger.info("=" * 60)
        logger.info("EVENT TYPE CLASSIFIER")
        logger.info("=" * 60)
        try:
            et_df, et_stats = builder.build_event_type_dataset()
            logger.info("Dataset built:\n%s", et_stats)

            if len(et_df) < 20:
                logger.warning("Too few event-type samples (%d) — skipping.", len(et_df))
            else:
                train_df, val_df, test_df, split_meta = splitter.split(
                    et_df, label_column="event_type", version=args.version
                )
                et_version = split_meta.version

                trainer = EventTypeTrainer(
                    cfg=cfg["event_type_classifier"],
                    registry_dir=registry_dir,
                )
                train_metrics = trainer.train(train_df, val_df, version=et_version)

                evaluator = EventTypeEvaluator(
                    model_dir=registry_dir / cfg["event_type_classifier"]["name"] / et_version,
                    reports_dir=reports_dir,
                )
                test_metrics = evaluator.evaluate(test_df)
                all_metrics["event_type"] = test_metrics

                entry = registry.register(
                    model_name=cfg["event_type_classifier"]["name"],
                    version=et_version,
                    task="event_type",
                    metrics={**train_metrics, **test_metrics},
                    model_type=cfg["event_type_classifier"].get("model_type", "logistic_regression"),
                    dataset_version=split_meta.version,
                )
                if entry["quality_passed"] or args.force_promote:
                    registry.promote(cfg["event_type_classifier"]["name"], et_version,
                                     force=args.force_promote)

        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Event-type training skipped: %s", exc)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    for task, m in all_metrics.items():
        logger.info(
            "%s — accuracy=%.3f  macro_f1=%.3f",
            task,
            m.get("accuracy", 0),
            m.get("macro_f1", m.get("val_macro_f1", 0)),
        )

    production = registry.list_models(status="production")
    logger.info("%d model(s) now in production:", len(production))
    for m in production:
        logger.info("  %s  v=%s  task=%s", m["name"], m["version"], m["task"])

    return 0


def _opt(root: Path, data_cfg: dict, key: str) -> Path | None:
    val = data_cfg.get(key)
    return resolve(root, val) if val else None


def _flatten_thresholds(raw: dict) -> dict:
    """Convert training.yaml threshold dict to ModelRegistry format."""
    return raw  # already in the correct format


if __name__ == "__main__":
    sys.exit(main())
