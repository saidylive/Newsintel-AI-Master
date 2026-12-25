"""Tests for ml.evaluation.bench_inference — timings come from a SYNTHETIC toy graph, never NewsIntel models."""
from __future__ import annotations

import csv
import importlib.util

import numpy as np
import pytest

from ml.evaluation import bench_inference as bi

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_latency_stats_known_values():
    st = bi.latency_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert st["median_ms"] == 3.0 and st["min_ms"] == 1.0 and st["max_ms"] == 100.0
    assert st["p95_ms"] == pytest.approx(np.percentile([1, 2, 3, 4, 100], 95))
    assert st["p99_ms"] >= st["p95_ms"] >= st["median_ms"]


def test_time_callable_counts_calls():
    calls = []
    out = bi.time_callable(lambda: calls.append(1), warmup=3, reps=7)
    assert len(calls) == 10 and len(out) == 7 and all(x >= 0 for x in out)


def test_make_inputs_shape_dtype_and_determinism():
    a, b = bi.make_inputs(3, 16, 50, seed=1), bi.make_inputs(3, 16, 50, seed=1)
    assert a["input_ids"].shape == (3, 16) and a["input_ids"].dtype == np.int64
    assert (a["input_ids"] == b["input_ids"]).all() and a["input_ids"].min() >= 3 and a["input_ids"].max() < 50
    assert a["attention_mask"].sum() == 48


def test_env_and_rss_are_real_values():
    env = bi.environment()
    assert env["cpu_count"] >= 1 and env["numpy"] != "" and bi.rss_mb() > 0
    assert set(env) <= set(bi.COLUMNS)


def test_mock_session_path_runs_and_is_flagged(tmp_path):
    rows = bi.bench_onnx(tmp_path / "x.onnx", name="m", backend="mock", batch_sizes=[1, 2], seq_lens=[4],
                         warmup=1, reps=3, synthetic=True, session_factory=bi.MockSession, run_id="t")
    assert len(rows) == 2 and all(r["status"] == "OK" and r["synthetic"] is True for r in rows)
    assert rows[1]["tokens_per_s"] > 0 and rows[0]["reps"] == 3


def test_missing_model_is_not_run_not_fabricated(tmp_path):
    rows = bi.bench_onnx(tmp_path / "nope.onnx", name="m", backend="onnx_int8", batch_sizes=[1],
                         seq_lens=[8], warmup=0, reps=1)
    assert len(rows) == 1 and rows[0]["status"] == "NOT_RUN" and rows[0]["reason"]
    assert rows[0]["median_ms"] == ""


@pytest.mark.skipif(HAS_TORCH, reason="torch present: NOT_RUN path not applicable")
def test_pytorch_path_not_run_without_torch(tmp_path):
    rows = bi.bench_pytorch(tmp_path, name="m", batch_sizes=[1], seq_lens=[8], warmup=0, reps=1)
    assert rows[0]["status"] == "NOT_RUN" and "torch" in rows[0]["reason"] and rows[0]["median_ms"] == ""


@pytest.mark.skipif(not HAS_ONNX, reason="onnx not installed")
def test_tiny_onnx_graph_runs_through_onnxruntime(tmp_path):
    p = tmp_path / "t.onnx"
    assert bi.build_tiny_onnx(p)
    rows = bi.bench_onnx(p, name="synthetic_tiny", backend="onnx_synthetic", batch_sizes=[1, 4],
                         seq_lens=[8, 16], warmup=1, reps=5, vocab=100, synthetic=True, threads=1)
    assert len(rows) == 4 and all(r["status"] == "OK" for r in rows)
    assert rows[0]["param_count"] == 100 * 16 + 16 * 2 + 1 + 1  # emb + w + two axes initialisers
    assert rows[0]["providers"].startswith("CPU")
    # bigger batch cannot be faster per-call by orders of magnitude; sanity on derived columns
    r = rows[-1]
    assert r["tokens_per_s"] == pytest.approx(r["batch_size"] * r["seq_len"] / (r["median_ms"] / 1e3), rel=1e-2)


def test_self_test_writes_csv_with_all_columns(tmp_path):
    out = tmp_path / "b.csv"
    rows = bi.self_test(out, reps=3, warmup=1)
    assert rows and all(r["status"] == "OK" and r["synthetic"] is True for r in rows)
    assert all("SYNTHETIC" in r["notes"] for r in rows)
    with out.open() as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == bi.COLUMNS
        assert len(list(rd)) == len(rows)


def test_cli_self_test_and_models_root_missing(tmp_path, capsys):
    out = tmp_path / "s.csv"
    assert bi.main(["--self-test", "--out", str(out)]) == 0
    assert "SYNTHETIC" in capsys.readouterr().out
    empty = tmp_path / "models"
    empty.mkdir()
    out2 = tmp_path / "m.csv"
    assert bi.main(["--models-root", str(empty), "--out", str(out2), "--compare-pytorch", "--reps", "1"]) == 0
    with out2.open() as f:
        st = {r["status"] for r in csv.DictReader(f)}
    assert st <= {"NOT_RUN"} and st
