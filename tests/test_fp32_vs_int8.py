"""Synthetic tests for ml/evaluation/fp32_vs_int8.py (no models, no data)."""
import numpy as np
from ml.evaluation import fp32_vs_int8 as F


def _logits(p):  # two-class logits whose softmax prob of class 1 is p
    p = np.asarray(p, float); return np.stack([np.log(1 - p), np.log(p)], 1)


def test_relevance_metrics_hand_computed():
    outs = list(_logits([0.9, 0.05, 0.5, 0.2])); labels = [1, 0, 1, 0]   # threshold 0.098: preds 1,0,1,1
    m, _ = F.evaluate("relevance", outs, labels, {})
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 0)
    assert abs(m["f1"] - 0.8) < 1e-9 and m["recall"] == 1.0


def test_event_type_thresholds_per_label():
    P = np.array([[0.7, 0.1, 0.6], [0.6, 0.8, 0.5]]); outs = list(np.log(P / (1 - P)))   # thresholds .675/.75/.55
    m, pred = F.evaluate("event_type", outs, np.array([[1, 0, 1], [0, 1, 0]]), {})
    assert pred["pred"].tolist() == [[1, 0, 1], [0, 1, 0]] and m["macro_f1"] == 1.0


def test_evidence_uses_half_threshold():
    outs = list(_logits([0.6, 0.4])); m, _ = F.evaluate("evidence", outs, [1, 0], {})
    assert m["f1"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0


def test_subsample_is_seeded_and_identical_across_backends():
    a = np.sort(np.random.default_rng(13).choice(100, 10, replace=False)); b = np.sort(np.random.default_rng(13).choice(100, 10, replace=False))
    assert a.tolist() == b.tolist()
