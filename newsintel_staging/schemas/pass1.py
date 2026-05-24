"""Pass-1 LLM classification schemas.

The Pass-1 LLM reads one article and returns a :class:`Pass1Output`. The
notebook (03_pass1_classification) calls the LLM, validates the response
against this schema, and persists one row per article in
``data/staging/03_pass1_results.parquet``.

Design notes
------------

- ``evidence_field`` + ``evidence_text`` capture the LLM's verbatim
  justification. The verification stage (notebook 08) builds a real
  :class:`~newsintel_staging.schemas.base.SourceSpan` from these by
  locating the text inside the article body. LLMs are unreliable at
  reporting character offsets, so we do that work ourselves.
- Pass-1 is strictly classification + evidence. Numbers, locations,
  dates, and entities all come from Pass-2 (notebooks 05-07).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Pass1EventType(StrEnum):
    """The four target event types the staging pipeline classifies."""

    accident = "accident"
    disaster = "disaster"
    crop_report = "crop_report"
    crime = "crime"


class Pass1Event(BaseModel):
    """One target event found in an article by the Pass-1 LLM."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    event_type: Pass1EventType = Field(
        ...,
        description="One of the four target types.",
    )
    evidence_text: str = Field(
        ...,
        min_length=1,
        description="Verbatim sentence from the article supporting this classification.",
    )
    evidence_field: Literal["title", "body"] = Field(
        ...,
        description="Which article field the evidence sentence came from.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="LLM's subjective probability that this label is correct.",
    )


class Pass1Output(BaseModel):
    """The full Pass-1 result for one article.

    A row in ``03_pass1_results.parquet``.
    """

    model_config = ConfigDict(extra="forbid")

    article_id: str = Field(..., min_length=1)
    no_event: bool = Field(
        ...,
        description="True iff the article contains no target event. ``events`` must be [].",
    )
    events: list[Pass1Event] = Field(
        default_factory=list,
        description="Zero or more target events. Multiple events of the same type are allowed.",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> "Pass1Output":
        if self.no_event and self.events:
            raise ValueError("no_event=True requires events=[]")
        if not self.no_event and not self.events:
            raise ValueError("no_event=False requires at least one event")
        return self
