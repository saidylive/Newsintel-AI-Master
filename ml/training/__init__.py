"""Training entry points — one module per published model.

    ml/training/train_event_detector.py       → saidylive/newsintel-relevance
    ml/training/train_event_classifier.py     → saidylive/newsintel-event-type
    ml/training/train_evidence_selector.py    → saidylive/newsintel-evidence
    ml/training/train_ner.py                  → saidylive/newsintel-ner
    ml/training/train_relation_extractor.py   → saidylive/newsintel-re

Each module is percent-format: it runs as a script *and* generates its Colab
notebook (see ``ml.tools.build_notebooks``). Hyper-parameters come from the
in-file ``CFG`` default, overlaid by ``ml/configs/<model>.yaml`` and
``NEWSINTEL_<MODEL>_*`` environment variables — see ``ml.common.config``.

Dispatch by model name with:

    python -m ml.training --model event_detection
"""

# model name → training module. The names match ml/models/ and model_registry.yaml.
ENTRYPOINTS: dict[str, str] = {
    "event_detection": "ml.training.train_event_detector",
    "event_classification": "ml.training.train_event_classifier",
    "evidence_selection": "ml.training.train_evidence_selector",
    "named_entity_recognition": "ml.training.train_ner",
    "relation_extraction": "ml.training.train_relation_extractor",
}

__all__ = ["ENTRYPOINTS"]
