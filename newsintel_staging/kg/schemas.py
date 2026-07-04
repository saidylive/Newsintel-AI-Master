"""Pydantic contract for joint NER + relation extraction (stage 14).

The LLM returns one :class:`EventKGExtraction` per incident. Validation is
deliberately strict about hallucination:

- every relation subject/object must be either the literal ``"INCIDENT"``
  token or the ``canonical`` of an entity extracted in the *same* response;
- relation names must come from the per-event-type vocabulary;
- PERSON / ORGANIZATION nodes are only minted downstream when
  ``is_named=True`` — generic mentions ("the accused", "a driver") carry
  their information as roles, not nodes.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #

INCIDENT_TOKEN = "INCIDENT"

ENTITY_TYPES = ("PERSON", "ORGANIZATION", "LOCATION", "FACILITY", "VEHICLE", "WEAPON")

#: Relations valid for every event type. Direction convention:
#:   <entity> --relation--> INCIDENT   (participation)
#:   INCIDENT --relation--> <entity>   (investigated_by / responded_by style)
#:   <entity> --relation--> <entity>   (affiliated_with, operated_by, located_at)
GENERIC_RELATIONS = frozenset(
    {"involved_in", "located_at", "affiliated_with", "co_mentioned_with"}
)

RELATIONS_BY_EVENT_TYPE: dict[str, frozenset[str]] = {
    "crime": frozenset(
        {
            "perpetrator_of",
            "victim_of",
            "accused_in",
            "arrested_in",
            "witness_of",
            "investigated_by",
            "recovered_from",
        }
    ),
    "accident": frozenset(
        {"casualty_of", "injured_in", "operated_by", "responded_by"}
    ),
    "disaster": frozenset(
        {"affected_by", "displaced_by", "evacuated_by", "responded_by"}
    ),
    "crop_report": frozenset({"reported_by", "affects_crop", "grown_in"}),
}


def allowed_relations(event_type: str) -> frozenset[str]:
    """Full relation vocabulary for one event type (generic ∪ type-specific)."""
    return GENERIC_RELATIONS | RELATIONS_BY_EVENT_TYPE.get(event_type, frozenset())


#: Relations whose canonical direction is <entity> --rel--> INCIDENT.
#: A reversed triple (INCIDENT --victim_of--> person) is auto-flipped.
PARTICIPATION_RELATIONS = frozenset(
    {
        "involved_in",
        "perpetrator_of",
        "victim_of",
        "accused_in",
        "arrested_in",
        "witness_of",
        "casualty_of",
        "injured_in",
        "affected_by",
        "displaced_by",
    }
)

#: Relations whose canonical direction is INCIDENT --rel--> <entity>.
AGENCY_RELATIONS = frozenset(
    {"investigated_by", "responded_by", "evacuated_by", "recovered_from", "reported_by"}
)


# --------------------------------------------------------------------------- #
# LLM response models
# --------------------------------------------------------------------------- #


class KGEntity(BaseModel):
    """One entity mention extracted from the event's evidence text."""

    mention: str = Field(description="Exact surface text as it appears in the source")
    canonical: str = Field(description="Normalized name, same script as the mention, titles stripped")
    entity_type: Literal[
        "PERSON", "ORGANIZATION", "LOCATION", "FACILITY", "VEHICLE", "WEAPON"
    ]
    is_named: bool = Field(
        description="True only for proper names. 'the accused'/'a truck driver' => false"
    )
    role: str | None = Field(
        default=None,
        description="victim | perpetrator | accused | official | responder | witness | owner | null",
    )
    lang: Literal["bn", "en"] | None = None

    @field_validator("mention", "canonical")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class KGRelation(BaseModel):
    """One (subject, relation, object) triple grounded in the event."""

    subject: str = Field(description="canonical of an extracted entity, or 'INCIDENT'")
    relation: str
    object: str = Field(description="'INCIDENT' or canonical of another extracted entity")
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str | None = Field(
        default=None, description="Shortest source snippet supporting this relation"
    )

    @field_validator("subject", "object", "relation")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class EventKGExtraction(BaseModel):
    """Top-level response schema handed to the LLM as a JSON schema."""

    entities: list[KGEntity] = Field(default_factory=list)
    relations: list[KGRelation] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


class KGValidationError(ValueError):
    """Raised when the LLM response cannot be parsed into the contract."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_and_validate(
    raw_content: str, event_type: str
) -> tuple[EventKGExtraction, list[str]]:
    """Parse the raw LLM string and enforce the anti-hallucination rules.

    Returns
    -------
    (extraction, warnings)
        ``extraction`` contains only surviving entities/relations.
        ``warnings`` lists every dropped item with a reason (audit trail).

    Raises
    ------
    KGValidationError
        If the content is not valid JSON / does not match the schema at all.
        (The extractor retries with a corrective message in that case.)
    """
    text = _FENCE_RE.sub("", raw_content or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise KGValidationError(f"invalid JSON: {exc}") from exc

    try:
        extraction = EventKGExtraction.model_validate(data)
    except Exception as exc:  # pydantic ValidationError
        raise KGValidationError(f"schema mismatch: {exc}") from exc

    warnings: list[str] = []

    # -- entities: drop empties, dedupe on (type, canonical) ---------------- #
    seen: set[tuple[str, str]] = set()
    entities: list[KGEntity] = []
    for ent in extraction.entities:
        if not ent.canonical or not ent.mention:
            warnings.append(f"entity dropped (empty name): {ent!r}")
            continue
        key = (ent.entity_type, ent.canonical.lower())
        if key in seen:
            continue  # silent dedupe — same entity repeated is not an error
        seen.add(key)
        entities.append(ent)

    canonicals = {e.canonical.lower() for e in entities}
    mentions = {e.mention.lower() for e in entities}
    vocab = allowed_relations(event_type)

    def _norm(name: str) -> str:
        """Map any casing of 'incident'/'the incident' onto the token."""
        if name.lower().strip(" \"'") in {"incident", "the incident", "this incident"}:
            return INCIDENT_TOKEN
        return name

    def _resolves(name: str) -> bool:
        low = name.lower()
        return name == INCIDENT_TOKEN or low in canonicals or low in mentions

    # -- relations: vocabulary + grounding guard + direction fix ------------- #
    relations: list[KGRelation] = []
    for rel in extraction.relations:
        subject, obj = _norm(rel.subject), _norm(rel.object)

        if rel.relation not in vocab:
            warnings.append(
                f"relation dropped (not in {event_type} vocab): {rel.relation}"
            )
            continue
        if subject == INCIDENT_TOKEN and obj == INCIDENT_TOKEN:
            warnings.append("relation dropped (INCIDENT on both sides)")
            continue

        # Deterministic direction repair — models flip these constantly.
        if (
            rel.relation in PARTICIPATION_RELATIONS
            and subject == INCIDENT_TOKEN
            and obj != INCIDENT_TOKEN
        ):
            subject, obj = obj, INCIDENT_TOKEN
            warnings.append(f"relation direction flipped: {rel.relation}")
        elif (
            rel.relation in AGENCY_RELATIONS
            and obj == INCIDENT_TOKEN
            and subject != INCIDENT_TOKEN
        ):
            subject, obj = INCIDENT_TOKEN, subject
            warnings.append(f"relation direction flipped: {rel.relation}")

        if not _resolves(subject):
            warnings.append(f"relation dropped (unknown subject): {subject!r}")
            continue
        if not _resolves(obj):
            warnings.append(f"relation dropped (unknown object): {obj!r}")
            continue
        relations.append(
            rel.model_copy(update={"subject": subject, "object": obj})
        )

    return EventKGExtraction(entities=entities, relations=relations), warnings
