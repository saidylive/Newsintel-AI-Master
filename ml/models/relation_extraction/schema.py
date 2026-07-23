"""I/O contract for the relation extractor.

Registry key ``re``; Hugging Face ``saidylive/newsintel-re``.

The authoritative label list is ``RELATIONS`` in
``ml/preprocessing/prepare_re_dataset.py``; this module mirrors it.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ml.models.common import StageOutput

#: 19 labels including the negative class. NO_RELATION is index 0 and is by far
#: the most common prediction — training samples two negatives per positive.
RELATIONS: tuple[str, ...] = (
    "NO_RELATION",
    "OCCURRED_IN",
    "OCCURRED_ON",
    "INVOLVES_PERSON",
    "INVOLVES_ORG",
    "INVOLVES_VEHICLE",
    "HAS_DEATH_COUNT",
    "HAS_INJURY_COUNT",
    "HAS_DAMAGE_COUNT",
    "HAS_AFFECTED_COUNT",
    "HAS_CROP",
    "HAS_PRODUCTION_AMOUNT",
    "HAS_CRIME_TYPE",
    "HAS_DISASTER_TYPE",
    "ARRESTED_BY",
    "REPORTED_BY",
    "LOCATED_IN",
    "PART_OF",
    "ALIAS_OF",
)


class RelationInput(BaseModel):
    """One candidate entity pair within one sentence.

    The model reads entity positions from inline markers, so the caller must
    wrap the head in ``[E1]…[/E1]`` and the tail in ``[E2]…[/E2]`` before
    encoding. Passing an unmarked sentence yields a confident NO_RELATION —
    a silent failure worth guarding against in the caller.
    """

    doc_id: str
    sentence: str = Field(description="Sentence with [E1]/[E2] markers applied")
    head: str = Field(description="Head entity surface form")
    tail: str = Field(description="Tail entity surface form")
    head_type: str | None = None
    tail_type: str | None = None


class Triple(BaseModel):
    head: str
    relation: str = Field(description="One of RELATIONS")
    tail: str
    score: float = Field(ge=0.0, le=1.0)


class RelationOutput(StageOutput):
    stage: str = "relation_extraction"
    triples: list[Triple] = Field(
        default_factory=list,
        description="NO_RELATION pairs are dropped before this list is built",
    )
