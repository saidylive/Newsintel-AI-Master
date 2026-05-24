"""Shared base schemas reused across event types and pipeline stages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceText(BaseModel):
    """A verbatim citation from one of the article's text fields.

    LLM-friendly: no character offsets (LLMs don't reliably report them).
    Verification (notebook 08) builds a real :class:`SourceSpan` from this
    by locating the text inside the article body.
    """

    model_config = ConfigDict(extra="forbid")

    field: Literal["title", "body"] = Field(
        ...,
        description="Which article field the citation comes from.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Verbatim substring copied from ``field`` — no paraphrasing.",
    )


class SourceSpan(BaseModel):
    """A character-offset span into one of an article's text fields.

    Built by the verification stage (notebook 08) from a Pass-1 / Pass-2
    ``evidence_text`` + ``evidence_field``. Pass-1 itself does NOT populate
    offsets -- LLMs don't reliably return them.
    """

    model_config = ConfigDict(extra="forbid")

    field: Literal["title", "body"] = Field(
        ...,
        description="Which article field the span refers to.",
    )
    start: int = Field(..., ge=0, description="Inclusive char offset within ``field``.")
    end: int = Field(..., ge=0, description="Exclusive char offset within ``field``.")
    text: str = Field(..., min_length=1, description="Verbatim substring at [start:end].")

    @model_validator(mode="after")
    def _check_offsets(self) -> "SourceSpan":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be > start ({self.start})")
        return self


class NumericValue(BaseModel):
    """One normalized numeric value lifted from a Pass-2 event.

    Produced by notebook 10. Each event yields zero or more NumericValues —
    one per populated numeric field (death_count, area_hectares, …) plus
    optionally one per parsed free-text amount (damage_amount_text → BDT).

    The ``span`` field is populated when notebook 10 successfully located
    the number's digit form in the article body. ``span = None`` means the
    number was extracted by Pass-2 but no matching substring was found,
    which is a verification warning (``located=False``).
    """

    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(
        ...,
        min_length=1,
        description="Source event field, e.g. 'death_count', 'damage_amount_text'.",
    )
    raw_text: str = Field(
        ...,
        min_length=1,
        description="Value as it appeared in the source (e.g., '3', '50 crore').",
    )
    value: float = Field(..., description="Canonical numeric value.")
    unit: str | None = Field(
        default=None,
        description='Canonical unit, e.g. "BDT", "USD", "hectares", "tonnes", "people".',
    )
    span: SourceSpan | None = Field(
        default=None,
        description="Span where the number was located in the article body. ``None`` if not located.",
    )
    located: bool = Field(
        default=False,
        description="True iff ``span`` is set. Convenience for downstream filtering.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class LocationMention(BaseModel):
    """A location parsed from an event's ``location_text``.

    Produced by notebook 09 (GeoNames BD resolver). Either ``geonames_id``
    is set (resolved hit) OR ``unresolved_reason`` is set (no good match).
    All admin fields are best-effort.
    """

    model_config = ConfigDict(extra="forbid")

    raw_text: str = Field(..., description="Original ``location_text`` from the Pass-2 event.")
    geonames_id: int | None = Field(default=None, description="GeoNames feature id, if resolved.")
    matched_name: str | None = Field(default=None, description="Gazetteer name that matched.")
    feature_code: str | None = Field(default=None, description='e.g., "PPL" (populated place), "ADM2" (district).')
    country: str | None = Field(default=None, description='Always "BD" when resolved against BD.txt.')
    division: str | None = Field(default=None, description="ADM1 name (e.g., 'Dhaka', 'Chattogram').")
    district: str | None = Field(default=None, description="ADM2 name (e.g., 'Tangail', 'Naogaon').")
    upazila: str | None = Field(default=None, description="ADM3 name when available.")
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    match_score: float = Field(default=0.0, ge=0.0, le=1.0, description="0..1 confidence (1.0 = exact match).")
    unresolved_reason: str | None = Field(
        default=None,
        description="Filled when no match was found (e.g., 'no_candidate_tokens').",
    )
