"""
Train and evaluate the multiclass event-type classifier.

Classes: accident | crime | disaster | crop_report

Outputs (saved to models/registry/<name>/<version>/)
  model.joblib      - Trained sklearn estimator (OvR LogReg or LinearSVC)
  vectorizer.joblib - Fitted TextFeatureExtractor
  metrics.json      - Per-class + macro metrics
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
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from ml.legacy_sklearn.features.text_features import TextFeatureExtractor

logger = logging.getLogger(__name__)

EVENT_TYPES = ("accident", "crime", "disaster", "crop_report")


def _build_model(cfg: dict[str, Any]):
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


class EventTypeTrainer:
    """
    Train a multiclass classifier for event type.

    Parameters
    ----------
    cfg         : Section `event_type_classifier` from training.yaml.
    registry_dir: Root path where artifacts are saved (models/registry/).
    """

    def __init__(self, cfg: dict[str, Any], registry_dir: Path | str) -> None:
        self.cfg          = cfg
        self.registry_dir = Path(registry_dir)
        self.model_name   = cfg.get("name", "event_type")

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        version: Optional[str] = None,
    ) -> dict[str, Any]:
        version = version or datetime.now(tz=timezone.utc).strftime("v%Y%m%d_%H%M%S")
        out_dir = self.registry_dir / self.model_name / version
        out_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Training %s — version %s", self.model_name, version)
        logger.info(
            "  Train: %d rows  |  Val: %d rows\n  Distribution: %s",
            len(train_df), len(val_df),
            train_df["event_type"].value_counts().to_dict(),
        )

        feat_cfg = self.cfg.get("features", {})
        vectorizer = TextFeatureExtractor(
            max_features=feat_cfg.get("max_features", 30_000),
            ngram_range=tuple(feat_cfg.get("ngram_range", [1, 2])),
            char_ngrams=feat_cfg.get("char_ngrams", True),
            sublinear_tf=feat_cfg.get("sublinear_tf", True),
            min_df=feat_cfg.get("min_df", 2),
        )

        le = LabelEncoder()
        y_train = le.fit_transform(train_df["event_type"])
        y_val   = le.transform(val_df["event_type"])

        X_train = vectorizer.fit_transform(train_df["text"].tolist())
        X_val   = vectorizer.transform(val_df["text"].tolist())

        model = _build_model(self.cfg)

        logger.info("Running 5-fold CV …")
        cv_scores = cross_val_score(
            _build_model(self.cfg),
            X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1_macro",
            n_jobs=1,   # serial: avoids joblib mmap disk pressure
        )
        logger.info("  CV macro F1: %.3f ± %.3f", cv_scores.mean(), cv_scores.std())

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        # Decode predictions back to string labels for the report
        target_names = list(le.classes_)
        report = classification_report(y_val, y_pred, target_names=target_names,
                                        output_dict=True, zero_division=0)

        per_class = {
            cls: {
                "precision": float(report[cls]["precision"]),
                "recall":    float(report[cls]["recall"]),
                "f1":        float(report[cls]["f1-score"]),
                "support":   int(report[cls]["support"]),
            }
            for cls in target_names
            if cls in report
        }

        metrics: dict[str, Any] = {
            "model_name":    self.model_name,
            "version":       version,
            "model_type":    self.cfg.get("model_type", "logistic_regression"),
            "classes":       target_names,
            "n_train":       len(train_df),
            "n_val":         len(val_df),
            "cv_macro_f1_mean": float(cv_scores.mean()),
            "cv_macro_f1_std":  float(cv_scores.std()),
            "val_accuracy":     float(report["accuracy"]),
            "val_macro_f1":     float(report["macro avg"]["f1-score"]),
            "val_weighted_f1":  float(report["weighted avg"]["f1-score"]),
            "per_class":        per_class,
            "label_distribution_train": {
                str(k): int(v)
                for k, v in train_df["event_type"].value_counts().items()
            },
            "label_distribution_val": {
                str(k): int(v)
                for k, v in val_df["event_type"].value_counts().items()
            },
            "label_encoder_classes": target_names,
            "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        }

        # Save label encoder alongside the model
        joblib.dump(model, out_dir / "model.joblib")
        joblib.dump(le,    out_dir / "label_encoder.joblib")
        vectorizer.save(out_dir / "vectorizer.joblib")
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False)
        )
        (out_dir / "config.json").write_text(
            json.dumps(self.cfg, indent=2, ensure_ascii=False)
        )

        self._log_summary(metrics)
        return metrics

    @staticmethod
    def _log_summary(m: dict[str, Any]) -> None:
        logger.info(
            "──── %s  %s ────\n"
            "  Val accuracy:    %.3f\n"
            "  Val macro F1:    %.3f\n"
            "  CV macro F1:     %.3f ± %.3f",
            m["model_name"], m["version"],
            m["val_accuracy"],
            m["val_macro_f1"],
            m["cv_macro_f1_mean"], m["cv_macro_f1_std"],
        )
        for cls, stats in m.get("per_class", {}).items():
            logger.info(
                "    %-15s  F1=%.3f  Prec=%.3f  Recall=%.3f  n=%d",
                cls, stats["f1"], stats["precision"], stats["recall"], stats["support"],
            )
