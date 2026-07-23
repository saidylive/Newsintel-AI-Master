"""Evidence Selector — target-conditioned sentence ranking (pipeline stage 3)."""
from ml.models.evidence_selection.schema import (
    EvidenceInput,
    EvidenceOutput,
    ScoredSentence,
)

__all__ = ["EvidenceInput", "EvidenceOutput", "ScoredSentence"]
