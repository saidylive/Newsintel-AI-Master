"""
Train and evaluate the binary relevance classifier (event vs no_event).

Model options
-------------
  logistic_regression : Fast, interpretable, strong baseline.
  linear_svc          : Often better on high-dim sparse TF-IDF.

Outputs (saved to models/registry/<name>/<version>/)
  model.joblib      - Trained sklearn estimator
  vectorizer.joblib - Fitted TextFeatureExtractor
  metrics.json      - Full training + val metrics
  config.json       - Training config snapshot
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import LinearSVC

from ml.legacy_sklearn.features.text_features import TextFeatureExtractor

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Model factory
# ──────────────────────────────────────────────────────────────────────────────

def _build_model(cfg: dict[str, Any]):
    """Instantiate classifier from training.yaml config section."""
    model_type = cfg.get("model_type", "logistic_regression")
    lr_cfg  = cfg.get("logistic_regression", {})
    svc_cfg = cfg.get("linear_svc", {})

    if model_type == "logistic_regression":
        return LogisticRegression(
            C=lr_cfg.get("C", 1.0),
            max_iter=lr_cfg.get("max_iter", 1000),
            class_weight=lr_cfg.get("class_weight", "balanced"),
            solver="lbfgs",
            random_state=42,
        )
    if model_type == "linear_svc":
        return LinearSVC(
            C=svc_cfg.get("C", 1.0),
            max_iter=svc_cfg.get("max_iter", 2000),
            class_weight=svc_cfg.get("class_weight", "balanced"),
            random_state=42,
        )
    raise ValueError(f"Unknown model_type: {model_type!r}")


# ──────────────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────────────

class BinaryRelevanceTrainer:
    """
    Train a binary event / no_event classifier.

    Parameters
    ----------
    cfg         : Section `binary_classifier` from training.yaml.
    registry_dir: Root path where artifacts are saved (models/registry/).
    """

    def __init__(self, cfg: dict[str, Any], registry_dir: Path | str) -> None:
        self.cfg          = cfg
        self.registry_dir = Path(registry_dir)
        self.model_name   = cfg.get("name", "binary_relevance")

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        version: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Fit the model on *train_df* and evaluate on *val_df*.

        Returns
        -------
        metrics dict with val_f1, val_precision, val_recall, cv_f1_mean, etc.
        """
        version = version or datetime.now(tz=timezone.utc).strftime("v%Y%m%d_%H%M%S")
        out_dir = self.registry_dir / self.model_name / version
        out_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Training %s — version %s", self.model_name, version)
        logger.info("  Train: %d rows  |  Val: %d rows", len(train_df), len(val_df))

        feat_cfg = self.cfg.get("features", {})
        vectorizer = TextFeatureExtractor(
            max_features=feat_cfg.get("max_features", 50_000),
            ngram_range=tuple(feat_cfg.get("ngram_range", [1, 2])),
            char_ngrams=feat_cfg.get("char_ngrams", True),
            sublinear_tf=feat_cfg.get("sublinear_tf", True),
            min_df=feat_cfg.get("min_df", 2),
        )

        X_train = vectorizer.fit_transform(train_df["text"].tolist())
        y_train = train_df["label"].values

        X_val = vectorizer.transform(val_df["text"].tolist())
        y_val = val_df["label"].values

        model = _build_model(self.cfg)

        # 5-fold CV on training data
        logger.info("Running 5-fold CV …")
        cv_scores = cross_val_score(
            _build_model(self.cfg),   # fresh estimator for CV
            X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1",
            n_jobs=1,   # serial: avoids joblib mmap disk pressure
        )
        logger.info("  CV F1: %.3f ± %.3f", cv_scores.mean(), cv_scores.std())

        # Final fit on full train split
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
        metrics: dict[str, Any] = {
            "model_name":    self.model_name,
            "version":       version,
            "model_type":    self.cfg.get("model_type", "logistic_regression"),
            "n_train":       len(train_df),
            "n_val":         len(val_df),
            "cv_f1_mean":    float(cv_scores.mean()),
            "cv_f1_std":     float(cv_scores.std()),
            "val_accuracy":  float(report["accuracy"]),
            "val_f1_event":  float(report.get("1", {}).get("f1-score", 0)),
            "val_precision_event": float(report.get("1", {}).get("precision", 0)),
            "val_recall_event":    float(report.get("1", {}).get("recall", 0)),
            "val_f1_no_event": float(report.get("0", {}).get("f1-score", 0)),
            "val_macro_f1":  float(report["macro avg"]["f1-score"]),
            "val_weighted_f1": float(report["weighted avg"]["f1-score"]),
            "label_distribution_train": {
                str(k): int(v)
                for k, v in zip(*np.unique(y_train, return_counts=True))
            },
            "label_distribution_val": {
                str(k): int(v)
                for k, v in zip(*np.unique(y_val, return_counts=True))
            },
            "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        }

        self._save_artifacts(out_dir, model, vectorizer, metrics)
        self._log_summary(metrics)
        return metrics

    def _save_artifacts(
        self,
        out_dir: Path,
        model: Any,
        vectorizer: TextFeatureExtractor,
        metrics: dict[str, Any],
    ) -> None:
        joblib.dump(model, out_dir / "model.joblib")
        vectorizer.save(out_dir / "vectorizer.joblib")
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False)
        )
        (out_dir / "config.json").write_text(
            json.dumps(self.cfg, indent=2, ensure_ascii=False)
        )
        logger.info("Artifacts saved to %s", out_dir)

    @staticmethod
    def _log_summary(m: dict[str, Any]) -> None:
        logger.info(
            "──── %s  %s ────\n"
            "  Val accuracy:  %.3f\n"
            "  Val F1 (event): %.3f  |  Precision: %.3f  |  Recall: %.3f\n"
            "  Val macro F1:   %.3f\n"
            "  CV F1: %.3f ± %.3f",
            m["model_name"], m["version"],
            m["val_accuracy"],
            m["val_f1_event"], m["val_precision_event"], m["val_recall_event"],
            m["val_macro_f1"],
            m["cv_f1_mean"], m["cv_f1_std"],
        )
