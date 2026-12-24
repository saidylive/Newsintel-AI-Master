"""Records what a training run did, for reporting and reproduction.

Each model gets ``reports/generic/runs/<model>/`` holding ``run.json`` (config,
duration, peak GPU memory, versions, parameter count, file sizes and hashes),
``log_history.json`` and the prediction records.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from ml.common.splits import file_sha256

BENGALI = re.compile(r"[ঀ-৿]")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def language_of(text: str) -> str:
    return "bn" if BENGALI.search(str(text)) else "en"


def backup_files(directory: Path, patterns: tuple[str, ...]) -> Path | None:
    """Copy matching files into ``<directory>/backup_<time>/`` before they are rewritten."""
    directory = Path(directory)
    hits = [p for pat in patterns for p in directory.glob(pat) if p.is_file()]
    if not hits:
        return None
    dest = directory / f"backup_{_stamp()}"
    dest.mkdir(parents=True)
    for p in hits:
        shutil.copy2(p, dest / p.name)
    print(f"backup, {len(hits)} existing file(s) → {dest}")
    return dest


def guard_model_dir(model_dir: Path) -> None:
    """Refuse to overwrite a trained model unless explicitly allowed."""
    if os.environ.get("NEWSINTEL_OVERWRITE") == "1":
        return
    if any((Path(model_dir) / name).exists() for name in WEIGHT_FILES):
        raise SystemExit(f"{model_dir} already holds a trained model. Rename that folder to keep "
                         "it, or set NEWSINTEL_OVERWRITE=1 to replace it.")


def write_jsonl(path: Path, records) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=_jsonable) + "\n")
    return path


def read_jsonl(path: Path) -> list[dict]:
    # Split on "\n" only: article text can hold U+2028, which splitlines() would break on.
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _jsonable(value):
    return value.tolist() if hasattr(value, "tolist") else str(value)


class Run:
    def __init__(self, model_key: str, root: Path, cfg: dict):
        self.dir = Path(root) / "reports" / "generic" / "runs" / model_key
        backup_files(self.dir, ("*.json", "*.jsonl"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.root = Path(root)
        self.data: dict = {"model": model_key, "config": cfg}

    def _save(self) -> None:
        (self.dir / "run.json").write_text(
            json.dumps(self.data, indent=2, default=_jsonable) + "\n")

    def train(self, trainer):
        """``trainer.train()`` with wall time and peak GPU memory recorded."""
        import torch
        import transformers

        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            commit = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip() or None
        except OSError:
            commit = None
        self.data.update(
            started_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit=commit,
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            device=torch.cuda.get_device_name(0) if cuda else "cpu",
            training_arguments=trainer.args.to_dict(),
            parameters=sum(p.numel() for p in trainer.model.parameters()),
        )
        t0 = time.perf_counter()
        result = trainer.train()
        self.data["train_duration_seconds"] = round(time.perf_counter() - t0, 1)
        self.data["peak_gpu_memory_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if cuda else None)
        self.data["peak_gpu_memory_reserved_bytes"] = (
            torch.cuda.max_memory_reserved() if cuda else None)
        self.data["best_checkpoint"] = trainer.state.best_model_checkpoint
        (self.dir / "log_history.json").write_text(
            json.dumps(trainer.state.log_history, indent=2) + "\n")
        self._save()
        return result

    def saved_model(self, model_dir: Path) -> None:
        """Record size and hash of the saved weights (call after ``save_model``)."""
        self.data["model_files"] = {
            p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
            for p in sorted(Path(model_dir).iterdir()) if p.is_file()}
        self._save()

    def predictions(self, records, name: str = "test_predictions.jsonl") -> Path:
        path = write_jsonl(self.dir / name, records)
        print(f"run, predictions → {path}")
        return path

    def metrics(self, name: str, body: dict) -> None:
        (self.dir / name).write_text(
            json.dumps(body, indent=2, default=_jsonable) + "\n")
