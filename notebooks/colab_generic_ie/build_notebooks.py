#!/usr/bin/env python
"""Convert the percent-format .py sources in src/ into Colab .ipynb notebooks.

Usage:  python notebooks/colab_generic_ie/build_notebooks.py

Uses jupytext when available, otherwise a built-in percent-format parser +
nbformat. Re-run after editing any src/*.py to regenerate its notebook.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "src"

# src file → output notebook name
NOTEBOOKS = {
    "nb00_full_pipeline_orchestrator.py": "00_full_pipeline_orchestrator.ipynb",
    "nb01_setup_and_data_download.py": "01_setup_and_data_download.ipynb",
    "nb02_prepare_generic_ner_dataset.py": "02_prepare_generic_ner_dataset.ipynb",
    "nb03_train_generic_ner_model.py": "03_train_generic_ner_model.ipynb",
    "nb04_prepare_relation_extraction_dataset.py": "04_prepare_relation_extraction_dataset.ipynb",
    "nb05_train_generic_re_model.py": "05_train_generic_re_model.ipynb",
    "nb06_kg_builder_and_entity_linking.py": "06_kg_builder_and_entity_linking.ipynb",
    "nb07_generic_json_extraction_pipeline.py": "07_generic_json_extraction_pipeline.ipynb",
    "nb08_evaluation_and_error_analysis.py": "08_evaluation_and_error_analysis.ipynb",
    "nb09_low_resource_export_and_inference_api.py": "09_low_resource_export_and_inference_api.ipynb",
    "nb10_event_type_classifier.py": "10_event_type_classifier.ipynb",
    "nb11_prepare_sentence_evidence_dataset.py": "11_prepare_sentence_evidence_dataset.ipynb",
    "nb12_train_generic_sentence_evidence_model.py": "12_train_generic_sentence_evidence_model.ipynb",
    "nb13_train_generic_relevance_classifier.py": "13_train_generic_relevance_classifier.ipynb",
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
            lines = [re.sub(r"^# ?", "", l) for l in lines]
        body = "\n".join(lines).strip("\n")
        if body.strip():
            out.append((kind, body))
    return out


def build(src_path: Path, out_path: Path) -> int:
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }
    for kind, body in parse_percent(src_path.read_text()):
        cell = (nbformat.v4.new_markdown_cell(body) if kind == "markdown"
                else nbformat.v4.new_code_cell(body))
        nb.cells.append(cell)
    nbformat.validate(nb)
    nbformat.write(nb, str(out_path))
    return len(nb.cells)


def main() -> int:
    missing = [f for f in NOTEBOOKS if not (SRC / f).exists()]
    if missing:
        print(f"missing sources: {missing}", file=sys.stderr)
        return 1
    for src_name, out_name in NOTEBOOKS.items():
        n = build(SRC / src_name, HERE / out_name)
        print(f"built, {out_name}, {n} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
