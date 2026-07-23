#!/usr/bin/env python
"""Generate the Colab .ipynb notebooks from the percent-format sources in ml/.

    make notebooks
    python -m ml.tools.build_notebooks

The Python modules under ``ml/`` are the source of truth; the notebooks in
``notebooks/colab_generic_ie/`` are build artifacts. Editing a .ipynb directly
will be overwritten on the next run. See CONTRIBUTING.md.

Uses jupytext when available, otherwise a built-in percent-format parser +
nbformat.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "notebooks" / "colab_generic_ie"

# repo-relative source module → output notebook name.
#
# The numeric notebook prefixes are the *build* order, which differs from the
# inference order (relevance → event_type → evidence → ner → re). Keeping the
# original numbers preserves every existing Colab bookmark and the run order
# documented in notebooks/colab_generic_ie/README.md.
NOTEBOOKS = {
    "pipelines/full_pipeline.py": "00_full_pipeline_orchestrator.ipynb",
    "ml/preprocessing/download_public_datasets.py": "01_setup_and_data_download.ipynb",
    "ml/preprocessing/prepare_ner_dataset.py": "02_prepare_generic_ner_dataset.ipynb",
    "ml/training/train_ner.py": "03_train_generic_ner_model.ipynb",
    "ml/preprocessing/prepare_re_dataset.py": "04_prepare_relation_extraction_dataset.ipynb",
    "ml/training/train_relation_extractor.py": "05_train_generic_re_model.ipynb",
    "ml/inference/kg_builder.py": "06_kg_builder_and_entity_linking.ipynb",
    "pipelines/extraction_pipeline.py": "07_generic_json_extraction_pipeline.ipynb",
    "ml/evaluation/evaluate_all.py": "08_evaluation_and_error_analysis.ipynb",
    "ml/inference/export_and_serve.py": "09_low_resource_export_and_inference_api.ipynb",
    "ml/training/train_event_classifier.py": "10_event_type_classifier.ipynb",
    "ml/preprocessing/prepare_evidence_dataset.py": "11_prepare_sentence_evidence_dataset.ipynb",
    "ml/training/train_evidence_selector.py": "12_train_generic_sentence_evidence_model.ipynb",
    "ml/training/train_event_detector.py": "13_train_generic_relevance_classifier.ipynb",
}

CELL_RE = re.compile(r"^# %%(?P<md> \[markdown\])?\s*$")


def parse_percent(text: str):
    """Yield (cell_type, source) from jupytext percent-format text."""
    cells, current, kind = [], [], None
    for line in text.splitlines():
        m = CELL_RE.match(line)
        if m:
            if current and kind:
                cells.append((kind, current))
            current, kind = [], ("markdown" if m.group("md") else "code")
        elif kind:
            current.append(line)
    if current and kind:
        cells.append((kind, current))

    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [re.sub(r"^# ?", "", line) for line in lines]
        body = "\n".join(lines).strip("\n")
        if body.strip():
            out.append((kind, body))
    return out


def _cell_id(notebook_name: str, index: int, body: str) -> str:
    """Deterministic cell id: stable across rebuilds, unique within a notebook.

    nbformat v4 ids must be 1-64 chars of ``[a-zA-Z0-9-_]``.
    """
    digest = hashlib.sha1(f"{notebook_name}:{index}:{body}".encode()).hexdigest()
    return digest[:12]


def build(src_path: Path, out_path: Path) -> int:
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }
    for index, (kind, body) in enumerate(parse_percent(src_path.read_text())):
        cell = (nbformat.v4.new_markdown_cell(body) if kind == "markdown"
                else nbformat.v4.new_code_cell(body))
        # nbformat assigns a random id per cell, which would make every rebuild
        # produce a diff even when the source is unchanged — turning `make
        # notebooks` into permanent churn and hiding real changes in review.
        # Derive the id from the output name and cell content instead.
        cell["id"] = _cell_id(out_path.name, index, body)
        nb.cells.append(cell)
    nbformat.validate(nb)
    nbformat.write(nb, str(out_path))
    return len(nb.cells)


def main() -> int:
    missing = [rel for rel in NOTEBOOKS if not (ROOT / rel).exists()]
    if missing:
        print(f"missing sources: {missing}", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for rel, out_name in NOTEBOOKS.items():
        n = build(ROOT / rel, OUT_DIR / out_name)
        print(f"built, {out_name}, {n} cells, from {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
