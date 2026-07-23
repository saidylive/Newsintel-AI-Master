"""I/O contract for the multilingual NER model.

Registry key ``ner``; Hugging Face ``saidylive/newsintel-ner``.

The authoritative label list is ``ENTITY_TYPES`` in
``ml/preprocessing/prepare_ner_dataset.py`` — this module mirrors it, and the
publisher reads the real one back from the trained model's ``config.json``
``id2label`` so a drift between the two cannot reach a release silently.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ml.models.common import StageOutput

#: 11 entity types. The model's tag set is BIO over these plus "O" — 23 tags.
ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",
    "ORG",
    "LOCATION",
    "DATE",
    "NUMBER",
    "QUANTITY",
    "VEHICLE",
    "CROP",
    "DISASTER_TYPE",
    "CRIME_TYPE",
    "FACILITY",
)

BIO_TAGS: tuple[str, ...] = ("O",) + tuple(
    f"{prefix}-{entity}" for entity in ENTITY_TYPES for prefix in ("B", "I")
)


class NERInput(BaseModel):
    doc_id: str
    text: str = Field(description="Raw text; the model tokenizes and aligns internally")


class Entity(BaseModel):
    """One extracted entity.

    Offsets are into the *input text as given*. Bengali is not byte-aligned to
    Latin script, so consumers must index with character offsets, never bytes.
    """

    type: str = Field(description="One of ENTITY_TYPES")
    text: str = Field(description="Surface form")
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    score: float = Field(ge=0.0, le=1.0, description="Mean subword probability for the span")


class NEROutput(StageOutput):
    stage: str = "named_entity_recognition"
    entities: list[Entity] = Field(default_factory=list, description="In document order")
