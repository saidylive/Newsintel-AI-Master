"""Hugging Face publishing entry point.

    python -m ml.publishing --model event_detection            # dry run
    python -m ml.publishing --model event_detection --publish  # actually upload
    python -m ml.publishing --all --publish --public

Dry run is the default: nothing is uploaded, nothing remote is created, and the
plan is printed in full — including which token source would have been used.
Model names match ``ml/models/`` and ``model_registry.yaml``; registry keys
(``relevance``, ``ner``, …) are accepted too.

The real work lives in :mod:`ml.publishing.publish`; this wrapper only
translates model names to registry keys and refuses to upload without an
explicit ``--publish``.
"""
from __future__ import annotations

import argparse
import runpy
import sys

from ml.common.registry import MODEL_SPECS, MODULE_NAMES, MODULE_TO_KEY

DEFAULT_NAMESPACE = "saidylive"


def to_registry_key(name: str) -> str:
    name = name.strip().lower().replace("-", "_")
    if name in MODEL_SPECS:
        return name
    if name in MODULE_TO_KEY:
        return MODULE_TO_KEY[name]
    raise SystemExit(
        f"unknown model: {name!r}\n"
        f"choose one of: {', '.join(sorted(MODULE_TO_KEY))}\n"
        f"(registry keys also accepted: {', '.join(sorted(MODEL_SPECS))})"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.publishing",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[],
                    help="model to publish; repeatable")
    ap.add_argument("--all", action="store_true", help="every model in the registry")
    ap.add_argument("--namespace", default=DEFAULT_NAMESPACE,
                    help=f"Hugging Face user or org (default: {DEFAULT_NAMESPACE})")
    ap.add_argument("--publish", action="store_true",
                    help="actually upload (default: dry run, uploads nothing)")
    ap.add_argument("--public", action="store_true",
                    help="create PUBLIC repos (default: private)")
    ap.add_argument("--version", help="override the version tag")
    ap.add_argument("--license", default="cc-by-nc-4.0")
    ap.add_argument("--include-pytorch", action="store_true",
                    help="also upload the full PyTorch dir (larger; for retraining)")
    ap.add_argument("--list", action="store_true", help="list models and their HF repos")
    args = ap.parse_args(argv)

    if args.list:
        print(f"{'model':<26} {'registry key':<14} hugging face repo")
        for key, spec in sorted(MODEL_SPECS.items(), key=lambda kv: MODULE_NAMES[kv[0]]):
            print(f"{MODULE_NAMES[key]:<26} {key:<14} {args.namespace}/{spec.hf_slug}")
        return 0

    if not args.model and not args.all:
        ap.print_help()
        return 2

    keys = list(MODEL_SPECS) if args.all else [to_registry_key(m) for m in args.model]

    forwarded = ["--namespace", args.namespace, "--models", *keys,
                 "--license", args.license]
    if args.version:
        forwarded += ["--version", args.version]
    if args.include_pytorch:
        forwarded.append("--include-pytorch")
    if args.public:
        forwarded.append("--public")
    if args.publish:
        forwarded.append("--publish")
    else:
        print("mode, DRY RUN — nothing will be uploaded (pass --publish to release)\n")

    sys.argv = ["publish.py", *forwarded]
    runpy.run_module("ml.publishing.publish", run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
