#!/usr/bin/env python
"""Delete the fp32 ONNX graphs, keeping INT8 — the artifact serving actually loads.

``model.onnx`` is a *quantization intermediate*: `export_onnx.py` writes it, then
quantizes it to ``model_int8.onnx``. Serving (and `_pick_onnx`) always prefer
INT8, so the fp32 copy is ~1.1 GB of dead weight per model on Drive and in every
published HF bundle.

SAFETY: an fp32 file is only removed when a healthy ``model_int8.onnx`` sits
beside it. If INT8 is missing or suspiciously small, the fp32 graph is the only
usable artifact and is KEPT — deleting it would leave a bundle with no model.

    python ml/inference/prune_fp32_onnx.py            # dry run — show what would go
    python ml/inference/prune_fp32_onnx.py --delete   # actually remove
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

MIN_INT8_BYTES = 50_000_000        # a real XLM-R base INT8 graph is ~279 MB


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


def scan(models_root: Path) -> list[dict]:
    out = []
    for fp32 in sorted(models_root.rglob("model.onnx")):
        int8 = fp32.with_name("model_int8.onnx")
        i8sz = int8.stat().st_size if int8.exists() else 0
        safe = i8sz >= MIN_INT8_BYTES
        out.append({"fp32": fp32, "fp32_size": fp32.stat().st_size,
                    "int8_size": i8sz, "safe": safe,
                    "reason": "" if safe else
                              ("no model_int8.onnx beside it" if i8sz == 0
                               else f"int8 only {i8sz/1e6:.0f}MB — looks truncated")})
    return out


def main() -> int:
    root = _root()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-root", default=str(root / "models" / "generic"))
    ap.add_argument("--delete", action="store_true", help="actually delete (default: dry run)")
    args = ap.parse_args()

    models_root = Path(args.models_root)
    if not models_root.exists():
        print(f"ERROR: {models_root} does not exist")
        return 2
    rows = scan(models_root)
    if not rows:
        print(f"no fp32 model.onnx found under {models_root} — nothing to do.")
        return 0

    print(f"{'fp32':>9} {'int8':>9}  status   path")
    print("-" * 78)
    freeable = 0
    for r in rows:
        status = "DELETE" if r["safe"] else "KEEP"
        if r["safe"]:
            freeable += r["fp32_size"]
        print(f"{r['fp32_size']/1e6:8.0f}M {r['int8_size']/1e6:8.0f}M  {status:<7}  "
              f"{r['fp32'].relative_to(models_root)}"
              + (f"   ← {r['reason']}" if r["reason"] else ""))
    print("-" * 78)
    kept = [r for r in rows if not r["safe"]]
    print(f"deletable: {sum(1 for r in rows if r['safe'])}/{len(rows)}  "
          f"→ frees {freeable/1e9:.2f} GB")
    if kept:
        print(f"KEEPING {len(kept)} fp32 file(s) — no healthy INT8 beside them "
              f"(deleting would leave those bundles with no model).")

    if not args.delete:
        print("\nDRY RUN — nothing deleted. Re-run with --delete to remove.")
        return 0

    freed = 0
    for r in rows:
        if not r["safe"]:
            continue
        try:
            sz = r["fp32_size"]
            r["fp32"].unlink()
            freed += sz
            print(f"  removed {r['fp32'].relative_to(models_root)}")
        except Exception as exc:
            print(f"  FAILED {r['fp32']}: {exc}")
    print(f"\nfreed {freed/1e9:.2f} GB.")
    print("Next: re-run publish_models.py so the manifests stop advertising an "
          "fp32 artifact that no longer exists.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
