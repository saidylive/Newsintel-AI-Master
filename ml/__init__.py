"""NewsIntel AI — the machine-learning layer.

    ml.common         registry contract + configuration overlay
    ml.models         per-model schemas, pre/post-processing, documentation
    ml.preprocessing  dataset construction from silver labels + public corpora
    ml.training       one entry point per model
    ml.evaluation     one entry point per model + shared metrics
    ml.inference      ONNX export and the CPU serving path
    ml.publishing     Hugging Face bundle validation and upload
    ml.configs        one YAML per model — the reproducible training contract
    ml.tools          repo tooling (Colab notebook generation)
    ml.legacy_sklearn superseded TF-IDF baseline, retained for provenance

The five models and their Hugging Face release locations are indexed in
``model_registry.yaml`` at the repository root.
"""

__version__ = "0.2.0"
