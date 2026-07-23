"""Config-driven training dispatcher.

    python -m ml.training --model event_detection
    python -m ml.training --model ner --config ml/configs/named_entity_recognition.yaml
    python -m ml.training --list

Thin by design: it resolves the model name, points ``NEWSINTEL_CONFIG`` at the
chosen config, and executes the model's training module. All real work stays in
that module, which is also the source of its Colab notebook.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys

from ml.common.registry import MODULE_NAMES
from ml.training import ENTRYPOINTS

# Accept registry keys ("ner") as well as module names ("named_entity_recognition").
ALIASES = {key: module for key, module in MODULE_NAMES.items()}


def resolve(name: str) -> str:
    name = name.strip().lower().replace("-", "_")
    name = ALIASES.get(name, name)
    if name not in ENTRYPOINTS:
        raise SystemExit(
            f"unknown model: {name!r}\n"
            f"choose one of: {', '.join(sorted(ENTRYPOINTS))}\n"
            f"(registry aliases also accepted: {', '.join(sorted(ALIASES))})"
        )
    return name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.training",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="model to train (see --list)")
    parser.add_argument("--config", help="YAML config; defaults to ml/configs/<model>.yaml")
    parser.add_argument("--list", action="store_true", help="list available models and exit")
    args = parser.parse_args(argv)

    if args.list or not args.model:
        print("available models:")
        for name, module in sorted(ENTRYPOINTS.items()):
            print(f"  {name:<26} {module}")
        return 0 if args.list else 2

    name = resolve(args.model)
    if args.config:
        os.environ["NEWSINTEL_CONFIG"] = args.config
    module = ENTRYPOINTS[name]
    print(f"train, {name}, module {module}", flush=True)
    runpy.run_module(module, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
