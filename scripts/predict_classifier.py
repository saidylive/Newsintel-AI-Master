#!/usr/bin/env python
"""Run a trained NewsIntel AI classifier on text."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newsintel_nlp.classifiers import TransformerClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--labels", required=True, help="Comma-separated labels used if label_mapping.json is absent")
    parser.add_argument("--text", required=True)
    parser.add_argument("--max_length", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    classifier = TransformerClassifier(args.model_path, labels=labels, max_length=args.max_length)
    result = classifier.predict(args.text)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
