"""Evaluation entry points.

``evaluate_all.py`` is the shared harness: it scores every trained model that
is present on disk and writes one metrics JSON per model into
``reports/generic/``, under the filenames the registry's ``ModelSpec`` declares
(``metrics_file``). Those files are what the publisher embeds into each Hugging
Face model card, so the filename is part of the contract — see
``ml.common.registry``.

    python -m ml.evaluation --model event_detection
    python -m ml.evaluation --all
"""

# model name → the metrics file evaluation must produce under reports/generic/.
# Derived from ModelSpec.metrics_file; duplicated here only for discoverability.
from ml.common.registry import MODEL_SPECS, MODULE_NAMES

METRICS_FILES: dict[str, str] = {
    MODULE_NAMES[key]: spec.metrics_file for key, spec in MODEL_SPECS.items()
}

__all__ = ["METRICS_FILES"]
