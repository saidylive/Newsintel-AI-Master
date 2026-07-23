"""Relation Extractor — typed relations between entity pairs (pipeline stage 5)."""
from ml.models.relation_extraction.schema import (
    RELATIONS,
    RelationInput,
    RelationOutput,
    Triple,
)

__all__ = ["RELATIONS", "RelationInput", "RelationOutput", "Triple"]
