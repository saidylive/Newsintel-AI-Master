#!/usr/bin/env python
"""Latency / throughput / peak-memory benchmark for the served ONNX bundles.

Measures what ``newsintel_serving`` actually loads (``model_int8.onnx`` via
``onnxruntime`` on ``CPUExecutionProvider``, see newsintel_serving/onnx_backend.py)
for a grid of batch sizes x sequence lengths, with warm-up runs and N timed
repetitions. Nothing is ever estimated or defaulted: a model that is missing,
a backend that cannot run (e.g. PyTorch without torch) or a config that errors
yields a row with ``status`` = ``NOT_RUN`` / ``ERROR`` and a ``reason``.

Method (also written into every row's ``notes``)
------------------------------------------------
* Inputs are **synthetic token ids** of exactly ``seq_len`` tokens (seeded
  numpy RNG, ids in ``[3, vocab_size)``, attention mask all ones). Tokenisation
  is therefore **excluded**; this is pure model-forward time on a full-length,
  unpadded batch. ``tokens_per_s = batch * seq_len / latency``.
* Per config: ``warmup`` untimed runs, then ``reps`` runs timed with
  ``time.perf_counter_ns``; median / mean / std / p95 / p99 / min / max in ms.
* Peak memory: ``resource.getrusage(RUSAGE_SELF).ru_maxrss`` -- the *process
  lifetime* high-water mark (kB on Linux, bytes on macOS; normalised to MB).
  It never decreases, so ``peak_rss_mb`` is cumulative over everything the
  process did before; ``rss_before_load_mb`` / ``rss_after_load_mb`` are
  recorded per model for deltas. Use one process per model for clean peaks.
* CPU model/cores from /proc/cpuinfo (fallback ``platform``); thread count is
  ``--threads`` (0 = onnxruntime default) and is recorded.

Usage::

    python -m ml.evaluation.bench_inference --models-root models/generic \\
        --batch-sizes 1 8 32 --seq-lens 64 128 256 --warmup 5 --reps 30 --out bench.csv
    python -m ml.evaluation.bench_inference --onnx path/to/model_int8.onnx --name relevance
    python -m ml.evaluation.bench_inference --models-root models/generic --compare-pytorch
    python -m ml.evaluation.bench_inference --self-test   # harness check on a SYNTHETIC tiny model

``--compare-pytorch`` benchmarks ``<bundle>/../<pytorch_dir>`` with
transformers+torch on identical synthetic inputs; without torch/transformers it
emits ``NOT_RUN`` rows with the reason. ``--include-fp32`` also times
``model.onnx`` when the bundle has one.

Output CSV columns: see ``COLUMNS``. ``synthetic`` is True for ``--self-test``
rows, whose timings describe the toy graph and say nothing about NewsIntel models.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import resource
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

COLUMNS = [
    "run_id", "status", "reason", "backend", "model", "model_file", "file_size_mb", "param_count",
    "batch_size", "seq_len", "warmup", "reps", "threads", "median_ms", "mean_ms", "std_ms", "p95_ms",
    "p99_ms", "min_ms", "max_ms", "sentences_per_s", "tokens_per_s", "rss_before_load_mb",
    "rss_after_load_mb", "peak_rss_mb", "cpu_model", "cpu_count", "python", "numpy", "onnxruntime",
    "onnx", "torch", "transformers", "providers", "synthetic", "timestamp_utc", "notes",
]
METHOD_NOTE = ("synthetic token ids (tokenisation excluded); full-length unpadded batch; perf_counter_ns; "
               "peak_rss_mb is process-lifetime ru_maxrss (cumulative)")


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def rss_mb() -> float:
    """Process lifetime peak RSS in MB (ru_maxrss: kB on Linux, bytes on macOS)."""
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / (1024 * 1024) if sys.platform == "darwin" else v / 1024


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "cpu model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 0


def _version(mod: str) -> str:
    try:
        m = __import__(mod)
        return str(getattr(m, "__version__", "unknown"))
    except Exception:
        return "not_installed"


def environment() -> dict:
    return {"cpu_model": cpu_model(), "cpu_count": cpu_count(), "python": platform.python_version(),
            "numpy": _version("numpy"), "onnxruntime": _version("onnxruntime"), "onnx": _version("onnx"),
            "torch": _version("torch"), "transformers": _version("transformers")}


def latency_stats(samples_ms: list[float]) -> dict:
    a = np.asarray(samples_ms, dtype=float)
    return {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()),
            "std_ms": float(statistics.pstdev(a.tolist())) if len(a) > 1 else 0.0,
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}


def make_inputs(batch: int, seq_len: int, vocab: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"input_ids": rng.integers(3, max(vocab, 4), size=(batch, seq_len), dtype=np.int64),
            "attention_mask": np.ones((batch, seq_len), dtype=np.int64)}


def onnx_param_count(path: Path) -> int | str:
    """Sum of initializer sizes if the ``onnx`` package is available, else 'unknown'."""
    try:
        import onnx
        m = onnx.load(str(path), load_external_data=False)
        return int(sum(int(np.prod(i.dims)) if len(i.dims) else 1 for i in m.graph.initializer)
                   if m.graph.initializer else 0)
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# Timing core
# --------------------------------------------------------------------------- #
def time_callable(fn, warmup: int, reps: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append((time.perf_counter_ns() - t0) / 1e6)
    return out


def _base_row(run_id, env, **kw) -> dict:
    row = dict.fromkeys(COLUMNS, "")
    row.update(env)
    row.update({"run_id": run_id, "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "notes": METHOD_NOTE, "synthetic": False})
    row.update(kw)
    return row


def bench_onnx(onnx_path: Path, *, name: str, backend: str, batch_sizes, seq_lens, warmup: int, reps: int,
               threads: int = 0, vocab: int = 1000, run_id: str = "", synthetic: bool = False,
               session_factory=None, env: dict | None = None, seed: int = 0) -> list[dict]:
    """Benchmark one ONNX graph over the (batch, seq_len) grid; always returns rows."""
    env = env or environment()
    base = {"backend": backend, "model": name, "model_file": onnx_path.name, "warmup": warmup, "reps": reps,
            "threads": threads, "synthetic": synthetic}
    try:
        base["file_size_mb"] = round(onnx_path.stat().st_size / 1e6, 3) if onnx_path.exists() else ""
    except OSError:
        pass
    rows: list[dict] = []
    try:
        rss0 = rss_mb()
        if session_factory is not None:
            sess = session_factory(onnx_path)
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        rss1 = rss_mb()
    except Exception as exc:
        return [_base_row(run_id, env, status="NOT_RUN", reason=f"cannot load {onnx_path}: "
                          f"{type(exc).__name__}: {exc}", **base)]
    base.update({"param_count": onnx_param_count(onnx_path) if onnx_path.exists() else "unknown",
                 "rss_before_load_mb": round(rss0, 1), "rss_after_load_mb": round(rss1, 1),
                 "providers": ",".join(getattr(sess, "get_providers", lambda: ["mock"])())})
    wanted = {i.name: i for i in sess.get_inputs()}
    for b in batch_sizes:
        for L in seq_lens:
            try:
                feed = make_inputs(b, L, vocab, seed)
                feed = {k: v for k, v in feed.items() if k in wanted}
                for extra, info in wanted.items():
                    if extra not in feed:      # e.g. token_type_ids
                        feed[extra] = np.zeros((b, L), dtype=np.int64)
                lat = time_callable(lambda f=feed: sess.run(None, f), warmup, reps)
                st = latency_stats(lat)
                rows.append(_base_row(run_id, env, status="OK", reason="", batch_size=b, seq_len=L,
                                      sentences_per_s=round(b / (st["median_ms"] / 1e3), 2),
                                      tokens_per_s=round(b * L / (st["median_ms"] / 1e3), 1),
                                      peak_rss_mb=round(rss_mb(), 1),
                                      **{k: round(v, 4) for k, v in st.items()}, **base))
            except Exception as exc:
                rows.append(_base_row(run_id, env, status="ERROR", batch_size=b, seq_len=L,
                                      reason=f"{type(exc).__name__}: {exc}", **base))
    return rows


def bench_pytorch(model_dir: Path | None, *, name: str, batch_sizes, seq_lens, warmup, reps, threads=0,
                  vocab=1000, run_id="", env=None, seed=0) -> list[dict]:
    """PyTorch FP32 on identical synthetic inputs; NOT_RUN (with reason) when torch is unavailable."""
    env = env or environment()
    base = {"backend": "pytorch_fp32", "model": name, "warmup": warmup, "reps": reps, "threads": threads}
    try:
        import torch
    except Exception as exc:
        return [_base_row(run_id, env, status="NOT_RUN", reason=f"torch not installed ({type(exc).__name__})",
                          **base)]
    try:
        from transformers import AutoModelForSequenceClassification
    except Exception as exc:
        return [_base_row(run_id, env, status="NOT_RUN",
                          reason=f"transformers not installed ({type(exc).__name__})", **base)]
    if model_dir is None or not Path(model_dir).is_dir():
        return [_base_row(run_id, env, status="NOT_RUN", reason=f"pytorch checkpoint dir not found: {model_dir}",
                          **base)]
    if threads:
        torch.set_num_threads(threads)
    try:
        rss0 = rss_mb()
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()
        rss1 = rss_mb()
    except Exception as exc:       # token-classification checkpoints etc.
        return [_base_row(run_id, env, status="NOT_RUN",
                          reason=f"cannot load {model_dir} as sequence classifier: {type(exc).__name__}: {exc}",
                          **base)]
    base.update({"param_count": int(sum(p.numel() for p in model.parameters())),
                 "rss_before_load_mb": round(rss0, 1), "rss_after_load_mb": round(rss1, 1),
                 "model_file": Path(model_dir).name})
    rows = []
    for b in batch_sizes:
        for L in seq_lens:
            try:
                f = make_inputs(b, L, vocab, seed)
                t = {k: torch.from_numpy(v) for k, v in f.items()}
                with torch.inference_mode():
                    lat = time_callable(lambda t=t: model(**t), warmup, reps)
                st = latency_stats(lat)
                rows.append(_base_row(run_id, env, status="OK", batch_size=b, seq_len=L,
                                      sentences_per_s=round(b / (st["median_ms"] / 1e3), 2),
                                      tokens_per_s=round(b * L / (st["median_ms"] / 1e3), 1),
                                      peak_rss_mb=round(rss_mb(), 1),
                                      **{k: round(v, 4) for k, v in st.items()}, **base))
            except Exception as exc:
                rows.append(_base_row(run_id, env, status="ERROR", batch_size=b, seq_len=L,
                                      reason=f"{type(exc).__name__}: {exc}", **base))
    return rows


# --------------------------------------------------------------------------- #
# Synthetic model for --self-test
# --------------------------------------------------------------------------- #
class MockSession:
    """Fallback when the ``onnx`` package is unavailable: sums ids -> 2 logits. Timings are meaningless."""

    class _I:
        def __init__(self, n):
            self.name = n

    def __init__(self, _path=None):
        self._w = np.random.default_rng(0).standard_normal((1, 2)).astype(np.float32)

    def get_inputs(self):
        return [self._I("input_ids"), self._I("attention_mask")]

    def get_providers(self):
        return ["MockProvider"]

    def run(self, _out, feed):
        x = (feed["input_ids"] * feed["attention_mask"]).astype(np.float32).mean(axis=1, keepdims=True)
        return [x @ self._w]


def build_tiny_onnx(path: Path, vocab: int = 100, dim: int = 16, classes: int = 2) -> bool:
    """Write a tiny embedding->masked-mean->linear classifier to ``path``. False if onnx is missing."""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except Exception:
        return False
    rng = np.random.default_rng(0)
    emb = numpy_helper.from_array(rng.standard_normal((vocab, dim)).astype(np.float32), "emb")
    w = numpy_helper.from_array(rng.standard_normal((dim, classes)).astype(np.float32), "w")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("Gather", ["emb", "input_ids"], ["e"]),                       # [B,S,D]
        helper.make_node("Cast", ["attention_mask"], ["m"], to=TensorProto.FLOAT),    # [B,S]
        helper.make_node("Unsqueeze", ["m", "axes_last"], ["m3"]),                    # [B,S,1]
        helper.make_node("Mul", ["e", "m3"], ["em"]),
        helper.make_node("ReduceSum", ["em", "axes"], ["pooled"], keepdims=0),        # [B,D]
        helper.make_node("MatMul", ["pooled", "w"], ["logits"]),                      # [B,C]
    ]
    axes_last = numpy_helper.from_array(np.array([2], dtype=np.int64), "axes_last")
    graph = helper.make_graph(
        nodes, "tiny_synthetic",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["B", "S"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", classes])],
        initializer=[emb, w, axes, axes_last])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return True


def self_test(out: Path | None = None, *, reps: int = 10, warmup: int = 2) -> list[dict]:
    """Run the harness on a tiny SYNTHETIC graph; rows carry synthetic=True."""
    env = environment()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tiny_synthetic.onnx"
        built = build_tiny_onnx(p)
        factory = None if built else MockSession
        note_name = "synthetic_tiny" if built else "synthetic_mock"
        rows = bench_onnx(p, name=note_name, backend="onnx_synthetic" if built else "mock",
                          batch_sizes=[1, 4], seq_lens=[8, 32], warmup=warmup, reps=reps, vocab=100,
                          run_id="self-test", synthetic=True, session_factory=factory, env=env)
    for r in rows:
        r["notes"] = ("SYNTHETIC self-test graph" + ("" if built else " (onnx package missing: MOCK session)")
                      + " -- not a NewsIntel model; " + METHOD_NOTE)
    if out:
        write_csv(rows, out)
    return rows


# --------------------------------------------------------------------------- #
# Bundles / CLI
# --------------------------------------------------------------------------- #
def find_bundles(models_root: Path) -> list[tuple[str, Path, Path | None]]:
    """(name, onnx_dir, pytorch_dir|None) from the registry if importable, else by directory scan."""
    out = []
    try:
        from newsintel_staging.extract import registry as R
        for name, spec in R.MODEL_SPECS.items():
            out.append((name, models_root / spec.onnx_dir, models_root / spec.pytorch_dir))
        return out
    except Exception:
        pass
    for d in sorted(p for p in models_root.iterdir() if p.is_dir()):
        out.append((d.name, d, None))
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-root", type=Path, default=None, help="e.g. models/generic")
    ap.add_argument("--onnx", type=Path, default=None, help="benchmark a single .onnx file")
    ap.add_argument("--name", default=None, help="model label for --onnx")
    ap.add_argument("--models", nargs="*", default=None, help="restrict to these model names")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = library default)")
    ap.add_argument("--vocab-size", type=int, default=1000,
                    help="synthetic ids are drawn from [3, vocab); keep below the model's vocab")
    ap.add_argument("--include-fp32", action="store_true")
    ap.add_argument("--compare-pytorch", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("bench_inference.csv"))
    a = ap.parse_args(argv)

    run_id = datetime.now(UTC).strftime("bench-%Y%m%dT%H%M%SZ")
    if a.self_test:
        rows = self_test(a.out, reps=min(a.reps, 10), warmup=min(a.warmup, 2))
        ok = sum(r["status"] == "OK" for r in rows)
        print(f"self-test: {ok}/{len(rows)} configs OK (SYNTHETIC model) -> {a.out}")
        return 0 if ok == len(rows) else 1

    env = environment()
    rows: list[dict] = []
    common = dict(batch_sizes=a.batch_sizes, seq_lens=a.seq_lens, warmup=a.warmup, reps=a.reps,
                  threads=a.threads, vocab=a.vocab_size, run_id=run_id, env=env)
    if a.onnx:
        rows += bench_onnx(a.onnx, name=a.name or a.onnx.parent.name,
                           backend="onnx_int8" if "int8" in a.onnx.name else "onnx_fp32", **common)
    elif a.models_root:
        for name, odir, pdir in find_bundles(a.models_root):
            if a.models and name not in a.models:
                continue
            int8 = odir / "model_int8.onnx"
            if int8.exists():
                rows += bench_onnx(int8, name=name, backend="onnx_int8", **common)
            else:
                rows.append(_base_row(run_id, env, status="NOT_RUN", backend="onnx_int8", model=name,
                                      reason=f"{int8} not found"))
            if a.include_fp32 and (odir / "model.onnx").exists():
                rows += bench_onnx(odir / "model.onnx", name=name, backend="onnx_fp32", **common)
            if a.compare_pytorch:
                rows += bench_pytorch(pdir, name=name, **{k: v for k, v in common.items()})
    else:
        ap.error("give --models-root, --onnx or --self-test")
    write_csv(rows, a.out)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("OK", "NOT_RUN", "ERROR")}
    print(f"wrote {a.out}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
