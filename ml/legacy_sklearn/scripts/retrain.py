#!/usr/bin/env python3
"""
Retraining pipeline — compares new model vs production, promotes if better.

What this script does
---------------------
1. Rebuild datasets from the latest staging parquets
   (includes any new articles processed since the last training run)
2. Train fresh model versions
3. Evaluate on held-out test set
4. Compare against the current production model using the primary metric
5. Register the new version in the model registry
6. Promote to production automatically if the new model is strictly better
7. Write a comparison report to reports/metrics/retrain_<timestamp>.json

Usage
-----
  python ml/legacy_sklearn/scripts/retrain.py

  # Promote even if the new model is not strictly better
  python ml/legacy_sklearn/scripts/retrain.py --force-promote

  # Skip event-type (e.g. insufficient new data)
  python ml/legacy_sklearn/scripts/retrain.py --skip-event-type

  # Dry run — train and evaluate but do not promote
  python ml/legacy_sklearn/scripts/retrain.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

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
logger = logging.getLogger("retrain")


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def resolve(root: Path, rel: str) -> Path:
    return (root / rel).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrain NewsIntel classifiers")
    parser.add_argument("--config",          default="ml/legacy_sklearn/config.yaml")
    parser.add_argument("--force-promote",   action="store_true")
    parser.add_argument("--skip-binary",     action="store_true")
    parser.add_argument("--skip-event-type", action="store_true")
    parser.add_argument("--dry-run",         action="store_true",
                        help="Train and evaluate but do NOT promote to production")
    args = parser.parse_args()

    cfg_path = resolve(ROOT, args.config)
    cfg      = load_config(cfg_path)
    data_cfg = cfg["data"]
    reg_cfg  = cfg["registry"]
    eval_cfg = cfg.get("evaluation", {})

    registry_dir = resolve(ROOT, reg_cfg["path"])
    reports_dir  = resolve(ROOT, eval_cfg.get("reports_dir", "reports"))
    dataset_dir  = resolve(ROOT, data_cfg["dataset_output_dir"])

    registry = ModelRegistry(registry_dir=registry_dir)
    splitter = DatasetSplitter(
        output_dir=dataset_dir,
        train_ratio=data_cfg["splits"]["train"],
        val_ratio=data_cfg["splits"]["val"],
        test_ratio=data_cfg["splits"]["test"],
        random_seed=data_cfg["splits"]["random_seed"],
    )
    builder = DatasetBuilder(
        articles_path=resolve(ROOT, data_cfg["articles_path"]),
        pass1_path=resolve(ROOT, data_cfg["pass1_path"]),
        pass2_accident_path=_opt(ROOT, data_cfg, "pass2_accident_path"),
        pass2_disaster_path=_opt(ROOT, data_cfg, "pass2_disaster_path"),
        pass2_crop_path=_opt(ROOT, data_cfg, "pass2_crop_path"),
        pass2_crime_path=_opt(ROOT, data_cfg, "pass2_crime_path"),
    )

    run_ts    = datetime.now(tz=timezone.utc).strftime("v%Y%m%d_%H%M%S")
    run_report: dict = {"run_id": run_ts, "dry_run": args.dry_run, "results": {}}

    # ═══════════════════════════════════════════════════════════════════════
    # Binary relevance
    # ═══════════════════════════════════════════════════════════════════════
    if not args.skip_binary:
        model_name = cfg["binary_classifier"]["name"]
        logger.info("=" * 60)
        logger.info("Retraining %s", model_name)
        logger.info("=" * 60)

        try:
            binary_df, stats = builder.build_binary_dataset()
            logger.info("Dataset:\n%s", stats)

            train_df, val_df, test_df, split_meta = splitter.split(
                binary_df, label_column="label", version=run_ts
            )

            trainer = BinaryRelevanceTrainer(
                cfg=cfg["binary_classifier"], registry_dir=registry_dir
            )
            train_m  = trainer.train(train_df, val_df, version=run_ts)
            evaluator = BinaryEvaluator(
                model_dir=registry_dir / model_name / run_ts,
                reports_dir=reports_dir,
            )
            test_m = evaluator.evaluate(test_df, threshold=eval_cfg.get("threshold", 0.5))

            entry = registry.register(
                model_name=model_name,
                version=run_ts,
                task="binary_relevance",
                metrics={**train_m, **test_m},
                model_type=cfg["binary_classifier"].get("model_type"),
                dataset_version=run_ts,
            )

            cmp = registry.compare_with_production(model_name, run_ts, "binary_relevance")
            logger.info(
                "Comparison — new=%.3f  prod=%.3f  Δ=%.3f  better=%s",
                cmp["candidate"]["score"], cmp["production"]["score"],
                cmp["delta"], cmp["is_better"],
            )

            promoted = False
            if not args.dry_run:
                if cmp["is_better"] or args.force_promote:
                    promoted = registry.promote(model_name, run_ts, force=args.force_promote)
                else:
                    logger.info("New model not better — keeping existing production.")

            run_report["results"]["binary_relevance"] = {
                **cmp, "promoted": promoted, "quality_passed": entry["quality_passed"]
            }

        except FileNotFoundError as exc:
            logger.error("Binary retrain skipped: %s", exc)

    # ═══════════════════════════════════════════════════════════════════════
    # Event type
    # ═══════════════════════════════════════════════════════════════════════
    if not args.skip_event_type:
        model_name = cfg["event_type_classifier"]["name"]
        logger.info("=" * 60)
        logger.info("Retraining %s", model_name)
        logger.info("=" * 60)

        try:
            et_df, stats = builder.build_event_type_dataset()
            logger.info("Dataset:\n%s", stats)

            if len(et_df) < 20:
                logger.warning("Too few samples (%d) — skipping event-type.", len(et_df))
            else:
                train_df, val_df, test_df, split_meta = splitter.split(
                    et_df, label_column="event_type", version=run_ts
                )

                trainer = EventTypeTrainer(
                    cfg=cfg["event_type_classifier"], registry_dir=registry_dir
                )
                train_m   = trainer.train(train_df, val_df, version=run_ts)
                evaluator = EventTypeEvaluator(
                    model_dir=registry_dir / model_name / run_ts,
                    reports_dir=reports_dir,
                )
                test_m = evaluator.evaluate(test_df)

                entry = registry.register(
                    model_name=model_name,
                    version=run_ts,
                    task="event_type",
                    metrics={**train_m, **test_m},
                    model_type=cfg["event_type_classifier"].get("model_type"),
                    dataset_version=run_ts,
                )

                cmp = registry.compare_with_production(model_name, run_ts, "event_type")
                logger.info(
                    "Comparison — new=%.3f  prod=%.3f  Δ=%.3f  better=%s",
                    cmp["candidate"]["score"], cmp["production"]["score"],
                    cmp["delta"], cmp["is_better"],
                )

                promoted = False
                if not args.dry_run:
                    if cmp["is_better"] or args.force_promote:
                        promoted = registry.promote(model_name, run_ts, force=args.force_promote)

                run_report["results"]["event_type"] = {
                    **cmp, "promoted": promoted, "quality_passed": entry["quality_passed"]
                }

        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Event-type retrain skipped: %s", exc)

    # ── Save run report ───────────────────────────────────────────────────────
    report_dir = reports_dir / "metrics"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"retrain_{run_ts}.json"
    report_path.write_text(json.dumps(run_report, indent=2, ensure_ascii=False))
    logger.info("Retrain report → %s", report_path)

    if args.dry_run:
        logger.info("Dry run — no promotions made.")

    return 0


def _opt(root: Path, data_cfg: dict, key: str) -> Path | None:
    val = data_cfg.get(key)
    return resolve(root, val) if val else None


if __name__ == "__main__":
    sys.exit(main())
