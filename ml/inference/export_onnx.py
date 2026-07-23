#!/usr/bin/env python
"""Export all 5 distilled models to INT8 ONNX in one run — no `optimum`.

Loads each trained PyTorch model from ``models/generic`` and exports it with the
built-in ``torch.onnx`` legacy exporter (``dynamo=False``) + ``onnxruntime``
dynamic INT8 quantization. This is the robust path the classifier notebooks
already use; running it here also fixes NER/RE, whose in-notebook `optimum`
export crashes on current Colab (``FLAX_WEIGHTS_NAME``).

Writes to the exact ``*_onnx`` dirs the registry/serving expect, so the flow is:

    python ml/inference/export_onnx.py           # → models/generic/**/*_onnx/{model,model_int8}.onnx
    python ml/publishing/publish.py --namespace <you>          # write manifests / publish
    python scripts/smoke_test_serving.py --compare             # validate

Run where the models live (Colab + Drive) with a GPU or CPU — export is cheap.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _root() -> Path:
    env = os.environ.get("NEWSINTEL_ROOT")
    if env:
        return Path(env)
    drive = Path("/content/drive/MyDrive/newsintel-ai")
    if drive.exists():
        return drive
    # Walk up to the repo root rather than counting directories: these scripts
    # moved from scripts/ to ml/{publishing,inference}/ in the monorepo
    # restructure, and a hard-coded depth silently resolves to the wrong root.
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "newsintel_staging").is_dir():
            return parent
    return here.parents[2]


# task → the AutoModel class name to load with
_MODEL_CLASS = {
    "ner": "AutoModelForTokenClassification",
    "re": "AutoModelForSequenceClassification",
    "relevance": "AutoModelForSequenceClassification",
    "event_type": "AutoModelForSequenceClassification",
    "evidence": "AutoModelForSequenceClassification",
}


def _dummy(tokenizer, spec):
    """A representative input per task — text-pair for evidence, else single text."""
    if spec.input_kind == "text-pair":
        return tokenizer("target condition", "a candidate sentence",
                         return_tensors="pt", truncation=True, max_length=spec.max_length)
    return tokenizer("example document text for onnx export",
                     return_tensors="pt", truncation=True, max_length=spec.max_length)


def export_one(spec, models_root: Path) -> dict:
    import torch
    from transformers import AutoTokenizer
    import transformers as T

    pt_dir = models_root / spec.pytorch_dir
    onnx_dir = models_root / spec.onnx_dir
    if not pt_dir.exists():
        return {"name": spec.name, "status": "SKIP", "detail": f"no pytorch dir {pt_dir}"}
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, int8_path = onnx_dir / "model.onnx", onnx_dir / "model_int8.onnx"

    tok = AutoTokenizer.from_pretrained(str(pt_dir), use_fast=True)
    model_cls = getattr(T, _MODEL_CLASS[spec.task])
    model = model_cls.from_pretrained(str(pt_dir)).eval().to("cpu")

    class _LogitsOnly(torch.nn.Module):          # HF returns a dataclass; ONNX wants a tensor
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    dummy = _dummy(tok, spec)
    seq_axis = {0: "batch", 1: "seq"}
    # dynamo=False → legacy exporter; the dynamo path forces opset 18 and emits a
    # graph INT8 quantize_dynamic rejects ([ShapeInferenceError]).
    torch.onnx.export(
        _LogitsOnly(model).eval(), (dummy["input_ids"], dummy["attention_mask"]), str(onnx_path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": seq_axis, "attention_mask": seq_axis, "logits": {0: "batch"}},
        opset_version=14, do_constant_folding=True, dynamo=False)
    tok.save_pretrained(str(onnx_dir))

    detail = f"fp32={onnx_path.stat().st_size/1e6:.0f}MB"
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
        detail += f", int8={int8_path.stat().st_size/1e6:.0f}MB"
    except Exception as exc:
        detail += f", INT8 skipped ({exc})"
    return {"name": spec.name, "status": "OK", "detail": f"{onnx_dir.name}: {detail}"}


def main() -> int:
    root = _root()
    for p in (*Path(__file__).resolve().parents[1:4], root):
        if (p / "newsintel_staging").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from newsintel_staging.extract import registry as R

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-root", default=str(root / "models" / "generic"))
    ap.add_argument("--models", nargs="*", default=list(R.MODEL_SPECS), choices=list(R.MODEL_SPECS))
    args = ap.parse_args()

    # ensure export deps (idempotent)
    for pkg in ("onnx", "onnxruntime"):
        try:
            __import__(pkg)
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

    models_root = Path(args.models_root)
    print(f"models root: {models_root}\n" + "=" * 70)
    results = []
    for name in args.models:
        try:
            r = export_one(R.MODEL_SPECS[name], models_root)
        except Exception as exc:
            r = {"name": name, "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}
        print(f"[{r['name']:<11}] {r['status']:<5} {r['detail']}")
        results.append(r)

    ok = sum(1 for r in results if r["status"] == "OK")
    print("=" * 70 + f"\nexported {ok}/{len(results)}. "
          f"Next: python ml/publishing/publish.py --namespace <you>")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
