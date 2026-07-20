#!/usr/bin/env python
"""Smoke + parity test for the serving pipeline. Run where the models live.

    pip install onnxruntime            # the serving runtime dep

    # 1) invariants only — proves the ONNX backends run end-to-end
    python scripts/smoke_test_serving.py

    # 2) parity — diff serving vs a prior notebook-00 run (recommended)
    python scripts/smoke_test_serving.py --compare \\
        --jsonl "$NEWSINTEL_ROOT/artifacts/generic/pipeline_extracted_events.jsonl" --limit 100

Exit code is non-zero if the invariants fail (pipeline crashes / produces nothing).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _root() -> Path:
    env = os.environ.get("NEWSINTEL_ROOT")
    if env:
        return Path(env)
    drive = Path("/content/drive/MyDrive/newsintel-ai")
    return drive if drive.exists() else Path(__file__).resolve().parent.parent


def main() -> int:
    root = _root()
    for p in (Path(__file__).resolve().parent.parent, root):
        if (p / "newsintel_serving").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-root", default=str(root / "models" / "generic"))
    ap.add_argument("--staging-root", default=str(root / "data" / "staging"))
    ap.add_argument("--compare", action="store_true", help="parity vs a notebook-00 JSONL")
    ap.add_argument("--jsonl", default=str(root / "artifacts" / "generic" / "pipeline_extracted_events.jsonl"))
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    # preflight: onnxruntime + bundle completeness
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        print("!!  onnxruntime not installed — `pip install onnxruntime` and re-run.")
        return 2
    from newsintel_staging.extract import registry as R
    from newsintel_serving import ServingPipeline
    from newsintel_serving import smoke

    models_root = Path(args.models_root)
    print(f"models root: {models_root}")
    incomplete = []
    for name, spec in R.MODEL_SPECS.items():
        b = R.discover(models_root, spec)
        print(f"  {name:<11} {'OK' if b.ok else 'INCOMPLETE'}"
              + ("" if b.ok else f"  ({'; '.join(b.warnings)})"))
        if not b.ok and name in ("relevance", "event_type", "ner"):
            incomplete.append(name)
    if incomplete:
        print(f"\nERROR: required models incomplete: {incomplete}. "
              f"Run the export cells / sync Drive.")
        return 2

    print("\nloading serving pipeline …")
    pipeline = ServingPipeline.from_source(models_root=str(models_root))

    # 1) invariants
    print("\n=== invariants (demo articles) ===")
    demo = smoke.run_demo(pipeline)
    for r in demo["results"]:
        if "error" in r:
            print(f"  {r['id']}: ERROR {r['error']}")
        else:
            res = r["result"]
            ev = res.get("event", {})
            print(f"  {r['id']}: relevant={res.get('relevant')} is_event={res.get('is_event')} "
                  f"type={ev.get('event_type')} attrs={ev.get('attributes')}")
    print(f"invariants: {'PASS' if demo['passed'] else 'FAIL'} "
          f"({demo['n_events']} events, {demo['n_errors']} errors)")

    # 2) parity
    if args.compare:
        print("\n=== parity vs notebook-00 ===")
        jp = Path(args.jsonl)
        if not jp.exists():
            print(f"  skipped — no JSONL at {jp}")
        else:
            bodies = smoke.load_bodies(models_root, Path(args.staging_root))
            if not bodies:
                print(f"  skipped — no article bodies under {args.staging_root}")
            else:
                rep = smoke.compare_against_jsonl(pipeline, jp, bodies, args.limit)
                print(f"  notebook events (with bodies): {rep['n_notebook_events']:,}")
                print(f"  compared            : {rep['compared']:,}")
                print(f"  gated out by serving: {rep['gated_out']:,}")
                print(f"  event_type agreement: {rep['event_type_agreement']}")
                print(f"  deaths agreement    : {rep['deaths_agreement']}")
                print(f"  location Jaccard    : {rep['location_jaccard_mean']}")
                for ex in rep["type_mismatch_examples"]:
                    print(f"    mismatch {ex['article_id']}: serving={ex['serving_type']} "
                          f"notebook={ex['notebook_type']}")

    return 0 if demo["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
