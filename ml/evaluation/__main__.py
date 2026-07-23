"""Evaluation dispatcher.

    python -m ml.evaluation --all
    python -m ml.evaluation --model named_entity_recognition
    python -m ml.evaluation --list

``evaluate_all.py`` scores every model it finds on disk in one pass, so
``--model`` restricts that harness via ``NEWSINTEL_EVAL_MODELS`` rather than
running a separate script per model.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys

from ml.common.registry import MODULE_NAMES
from ml.evaluation import METRICS_FILES

HARNESS = "ml.evaluation.evaluate_all"
ALIASES = dict(MODULE_NAMES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.evaluation",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="restrict evaluation to one model")
    parser.add_argument("--config", help="YAML config; defaults to ml/configs/<model>.yaml")
    parser.add_argument("--all", action="store_true", help="evaluate every model found on disk")
    parser.add_argument("--list", action="store_true", help="list models and their metrics files")
    args = parser.parse_args(argv)

    if args.list:
        print(f"{'model':<26} metrics file (under reports/generic/)")
        for name, metrics in sorted(METRICS_FILES.items()):
            print(f"{name:<26} {metrics or '(none declared)'}")
        return 0

    if not args.model and not args.all:
        parser.print_help()
        return 2

    if args.model:
        name = ALIASES.get(args.model.strip().lower().replace("-", "_"), args.model)
        if name not in METRICS_FILES:
            raise SystemExit(f"unknown model: {args.model!r}\n"
                             f"choose one of: {', '.join(sorted(METRICS_FILES))}")
        os.environ["NEWSINTEL_EVAL_MODELS"] = name
        print(f"evaluate, {name}", flush=True)
    else:
        os.environ.pop("NEWSINTEL_EVAL_MODELS", None)
        print("evaluate, all models present on disk", flush=True)

    if args.config:
        os.environ["NEWSINTEL_CONFIG"] = args.config

    runpy.run_module(HARNESS, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
