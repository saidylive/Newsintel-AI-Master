"""The five published models, one package each.

    event_detection            saidylive/newsintel-relevance
    event_classification       saidylive/newsintel-event-type
    evidence_selection         saidylive/newsintel-evidence
    named_entity_recognition   saidylive/newsintel-ner
    relation_extraction        saidylive/newsintel-re

Each package holds that model's input/output schema and any pre- or
post-processing that is specific to it. Shared concerns live elsewhere on
purpose:

    training          ml/training/train_<model>.py
    evaluation        ml/evaluation/
    dataset building  ml/preprocessing/
    runtime loading   newsintel_serving/  (manifest-driven, torch-free)
    release contract  ml/common/registry.py  →  model_registry.yaml

A model package therefore describes *what the model consumes and produces*, not
how it is trained or served.
"""
from ml.common.registry import MODULE_NAMES, MODULE_TO_KEY  # noqa: F401

MODELS: tuple[str, ...] = (
    "event_detection",
    "event_classification",
    "evidence_selection",
    "named_entity_recognition",
    "relation_extraction",
)

__all__ = ["MODELS", "MODULE_NAMES", "MODULE_TO_KEY"]
