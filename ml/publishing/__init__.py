"""Hugging Face release tooling.

    publish.py             build + validate + upload one bundle per model
    validate_registry.py   keep model_registry.yaml in step with the code registry

A *bundle* is self-describing: the ONNX graph(s), the tokenizer, any tuned
thresholds, and a ``model_manifest.json`` that tells a serving process the task,
labels, thresholds, max_length, and how to turn logits into a decision — with
no access to the training code. ``newsintel_serving`` consumes exactly that.

Nothing here holds a credential. The token is resolved at run time from the
environment, the Colab secret store, a local ``.env``, or ``hf auth login``, and
the chosen source is printed so a stale read-scope token shadowing a fresh
write-scope one is visible rather than a mysterious 403.
"""
from ml.common.registry import MODEL_SPECS, MODULE_NAMES  # noqa: F401

__all__ = ["MODEL_SPECS", "MODULE_NAMES"]
