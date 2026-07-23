"""
Full evaluation suite for trained classifiers.

Generates:
  reports/metrics/<model>_<version>_eval.json
  reports/confusion_matrices/<model>_<version>.png
  reports/error_analysis/<model>_<version>_fp.csv
  reports/error_analysis/<model>_<version>_fn.csv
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
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.legacy_sklearn.features.text_features import TextFeatureExtractor

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")   # headless — no display needed
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping confusion matrix image.")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Binary evaluator
# ──────────────────────────────────────────────────────────────────────────────

class BinaryEvaluator:
    """
    Evaluate a trained binary relevance classifier on a held-out test set.

    Parameters
    ----------
    model_dir    : Path to the versioned model directory (contains model.joblib, vectorizer.joblib).
    reports_dir  : Root reports directory.
    """

    def __init__(self, model_dir: Path | str, reports_dir: Path | str) -> None:
        self.model_dir   = Path(model_dir)
        self.reports_dir = Path(reports_dir)
        self.model_name  = self.model_dir.parent.name
        self.version     = self.model_dir.name

    def evaluate(self, test_df: pd.DataFrame, threshold: float = 0.5) -> dict[str, Any]:
        """
        Evaluate on *test_df* (must have 'text' and 'label' columns).

        Returns
        -------
        Full metrics dict (also saved as JSON).
        """
        model      = joblib.load(self.model_dir / "model.joblib")
        vectorizer = TextFeatureExtractor.load(self.model_dir / "vectorizer.joblib")

        X_test = vectorizer.transform(test_df["text"].tolist())
        y_test = test_df["label"].values

        y_pred = model.predict(X_test)

        # Probability for threshold tuning (if model supports it)
        y_prob: Optional[np.ndarray] = None
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            if threshold != 0.5:
                y_pred = (y_prob >= threshold).astype(int)

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        metrics: dict[str, Any] = {
            "model_name":  self.model_name,
            "version":     self.version,
            "split":       "test",
            "n_samples":   len(test_df),
            "threshold":   threshold,
            "accuracy":    float(accuracy_score(y_test, y_pred)),
            "f1_event":    float(report.get("1", {}).get("f1-score", 0)),
            "precision_event": float(report.get("1", {}).get("precision", 0)),
            "recall_event":    float(report.get("1", {}).get("recall", 0)),
            "f1_no_event": float(report.get("0", {}).get("f1-score", 0)),
            "macro_f1":    float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "true_positives":  int(((y_pred == 1) & (y_test == 1)).sum()),
            "false_positives": int(((y_pred == 1) & (y_test == 0)).sum()),
            "false_negatives": int(((y_pred == 0) & (y_test == 1)).sum()),
            "true_negatives":  int(((y_pred == 0) & (y_test == 0)).sum()),
            "evaluated_at": datetime.now(tz=timezone.utc).isoformat(),
        }

        if y_prob is not None:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))

        self._save_report(metrics)
        self._save_confusion_matrix(y_test, y_pred, ["no_event", "event"])
        self._save_error_analysis(test_df, y_test, y_pred, y_prob)
        self._log_summary(metrics)
        return metrics

    def _save_report(self, metrics: dict[str, Any]) -> None:
        out = self.reports_dir / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        fname = f"{self.model_name}_{self.version}_eval.json"
        (out / fname).write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        logger.info("Evaluation report → %s", out / fname)

    def _save_confusion_matrix(
        self, y_test: np.ndarray, y_pred: np.ndarray, labels: list[str]
    ) -> None:
        plt = _try_import_matplotlib()
        if plt is None:
            return
        cm_dir = self.reports_dir / "confusion_matrices"
        cm_dir.mkdir(parents=True, exist_ok=True)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f"{self.model_name}  {self.version}")
        fig.tight_layout()
        fname = f"{self.model_name}_{self.version}.png"
        fig.savefig(cm_dir / fname, dpi=120)
        plt.close(fig)
        logger.info("Confusion matrix → %s", cm_dir / fname)

    def _save_error_analysis(
        self,
        test_df: pd.DataFrame,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray],
    ) -> None:
        ea_dir = self.reports_dir / "error_analysis"
        ea_dir.mkdir(parents=True, exist_ok=True)
        base = f"{self.model_name}_{self.version}"

        df = test_df.copy()
        df["y_true"] = y_test
        df["y_pred"] = y_pred
        if y_prob is not None:
            df["p_event"] = y_prob

        fp = df[(df["y_pred"] == 1) & (df["y_true"] == 0)]
        fn = df[(df["y_pred"] == 0) & (df["y_true"] == 1)]

        fp.to_csv(ea_dir / f"{base}_fp.csv", index=False)
        fn.to_csv(ea_dir / f"{base}_fn.csv", index=False)
        logger.info(
            "Error analysis → FP=%d, FN=%d  saved to %s", len(fp), len(fn), ea_dir
        )

    @staticmethod
    def _log_summary(m: dict[str, Any]) -> None:
        logger.info(
            "──── Evaluation: %s %s ────\n"
            "  Accuracy:      %.3f\n"
            "  F1 (event):    %.3f  |  Precision: %.3f  |  Recall: %.3f\n"
            "  Macro F1:      %.3f\n"
            "  TP=%d  FP=%d  FN=%d  TN=%d",
            m["model_name"], m["version"],
            m["accuracy"],
            m["f1_event"], m["precision_event"], m["recall_event"],
            m["macro_f1"],
            m["true_positives"], m["false_positives"],
            m["false_negatives"], m["true_negatives"],
        )


# ──────────────────────────────────────────────────────────────────────────────
# Multiclass evaluator
# ──────────────────────────────────────────────────────────────────────────────

class EventTypeEvaluator:
    """Evaluate a trained multiclass event-type classifier on a held-out test set."""

    def __init__(self, model_dir: Path | str, reports_dir: Path | str) -> None:
        self.model_dir   = Path(model_dir)
        self.reports_dir = Path(reports_dir)
        self.model_name  = self.model_dir.parent.name
        self.version     = self.model_dir.name

    def evaluate(self, test_df: pd.DataFrame) -> dict[str, Any]:
        model      = joblib.load(self.model_dir / "model.joblib")
        le         = joblib.load(self.model_dir / "label_encoder.joblib")
        vectorizer = TextFeatureExtractor.load(self.model_dir / "vectorizer.joblib")

        X_test  = vectorizer.transform(test_df["text"].tolist())
        y_test  = le.transform(test_df["event_type"])
        y_pred  = model.predict(X_test)

        target_names = list(le.classes_)
        report = classification_report(y_test, y_pred, target_names=target_names,
                                        output_dict=True, zero_division=0)

        per_class = {
            cls: {
                "precision": float(report[cls]["precision"]),
                "recall":    float(report[cls]["recall"]),
                "f1":        float(report[cls]["f1-score"]),
                "support":   int(report[cls]["support"]),
            }
            for cls in target_names if cls in report
        }

        metrics: dict[str, Any] = {
            "model_name":  self.model_name,
            "version":     self.version,
            "split":       "test",
            "classes":     target_names,
            "n_samples":   len(test_df),
            "accuracy":    float(accuracy_score(y_test, y_pred)),
            "macro_f1":    float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "per_class":   per_class,
            "evaluated_at": datetime.now(tz=timezone.utc).isoformat(),
        }

        # Reports
        out = self.reports_dir / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        fname = f"{self.model_name}_{self.version}_eval.json"
        (out / fname).write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

        self._save_confusion_matrix(y_test, y_pred, target_names)
        self._save_error_analysis(test_df, le, y_test, y_pred)

        self._log_summary(metrics)
        return metrics

    def _save_confusion_matrix(
        self, y_test: np.ndarray, y_pred: np.ndarray, labels: list[str]
    ) -> None:
        plt = _try_import_matplotlib()
        if plt is None:
            return
        cm_dir = self.reports_dir / "confusion_matrices"
        cm_dir.mkdir(parents=True, exist_ok=True)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(ax=ax, colorbar=False, xticks_rotation=30)
        ax.set_title(f"{self.model_name}  {self.version}")
        fig.tight_layout()
        fname = f"{self.model_name}_{self.version}.png"
        fig.savefig(cm_dir / fname, dpi=120)
        plt.close(fig)
        logger.info("Confusion matrix → %s", cm_dir / fname)

    def _save_error_analysis(self, test_df, le, y_test, y_pred) -> None:
        ea_dir = self.reports_dir / "error_analysis"
        ea_dir.mkdir(parents=True, exist_ok=True)
        base = f"{self.model_name}_{self.version}"

        df = test_df.copy()
        df["y_true"] = le.inverse_transform(y_test)
        df["y_pred"] = le.inverse_transform(y_pred)
        errors = df[df["y_true"] != df["y_pred"]]
        errors.to_csv(ea_dir / f"{base}_errors.csv", index=False)
        logger.info("Error analysis → %d misclassified  saved to %s", len(errors), ea_dir)

    @staticmethod
    def _log_summary(m: dict[str, Any]) -> None:
        logger.info(
            "──── Evaluation: %s %s ────\n"
            "  Accuracy:    %.3f  |  Macro F1: %.3f",
            m["model_name"], m["version"],
            m["accuracy"], m["macro_f1"],
        )
        for cls, s in m.get("per_class", {}).items():
            logger.info(
                "    %-15s  F1=%.3f  Prec=%.3f  Recall=%.3f  n=%d",
                cls, s["f1"], s["precision"], s["recall"], s["support"],
            )
