"""Sentence-level relation annotation contract (distillation track, Phase 4).

One LLM call per evidence sentence: given the sentence and its (already
grounded) entities, the teacher returns every relation triple it can
support from the text. Entity pairs the teacher does NOT link become
``no_relation`` negatives — a relation classifier is useless without them.
"""

from __future__ import annotations

import json
import re
from itertools import combinations

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------- #
# Relation taxonomy (15 + the mandatory negative class)
# --------------------------------------------------------------------------- #

RELATION_TYPES: tuple[str, ...] = (
    "occurred_in",
    "occurred_on",
    "collided_with",
    "caused",
    "affected",
    "injured",
    "killed",
    "responded_to",
    "rescued",
    "reported_by",
    "belongs_to",
    "located_in",
    "transported_to",
    "damaged",
    "related_to",
)

NO_RELATION = "no_relation"

#: Full label set for the classifier (training notebook uses this order).
RE_LABELS: tuple[str, ...] = RELATION_TYPES + (NO_RELATION,)

RELATION_GUIDE: dict[str, str] = {
    "occurred_in": "event happened in a place (accident occurred_in Gabtoli)",
    "occurred_on": "event happened on a date/time (collision occurred_on Friday)",
    "collided_with": "vehicle hit vehicle/object (bus collided_with truck)",
    "caused": "X caused Y (fog caused accident)",
    "affected": "event/condition affected people/area/crop",
    "injured": "event/actor injured persons/NUMBER of people",
    "killed": "event/actor killed persons/NUMBER of people",
    "responded_to": "organization responded to the event (police responded_to crash)",
    "rescued": "organization/person rescued people",
    "reported_by": "information reported by a person/organization",
    "belongs_to": "person/vehicle belongs to organization/person",
    "located_in": "place located inside a larger place (Gabtoli located_in Dhaka)",
    "transported_to": "victims transported to hospital",
    "damaged": "event damaged property/vehicle/crop",
    "related_to": "clearly connected but no other relation fits",
}

# --------------------------------------------------------------------------- #
# LLM response model
# --------------------------------------------------------------------------- #


class RETriple(BaseModel):
    subject: str = Field(description="entity text, copied exactly from the list")
    relation: str
    object: str = Field(description="entity text, copied exactly from the list")

    @field_validator("subject", "object", "relation")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class SentenceRelations(BaseModel):
    relations: list[RETriple] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

RE_SYSTEM_PROMPT = (
    "You are an expert relation annotator for Bangladeshi news text "
    "(Bengali, English, or mixed).\n\n"
    "Given a sentence and its entities, output every relation the sentence "
    "STATES between two of those entities, using EXACTLY these relation names:\n"
    + "\n".join(f"- {r}: {d}" for r, d in RELATION_GUIDE.items())
    + "\n\nRULES\n"
    "- subject and object MUST be copied exactly from the entity list — nothing else.\n"
    "- Only relations the sentence itself supports. No world knowledge, no guessing.\n"
    "- Direction matters: 'bus collided_with truck' has subject=bus, object=truck; "
    "'victims transported_to hospital' has subject=victims-entity, object=hospital.\n"
    "- Not every entity pair is related — output only real relations. "
    "An empty list is a valid answer.\n"
    "Respond with JSON only."
)


def build_re_messages(sentence: str, entities: list[tuple[str, str]]) -> list[dict]:
    ent_lines = "\n".join(f"- {text}  ({etype})" for text, etype in entities)
    return [
        {"role": "system", "content": RE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"SENTENCE: {sentence}\n\nENTITIES:\n{ent_lines}\n\n"
                "List the relations now."
            ),
        },
    ]


# --------------------------------------------------------------------------- #
# Validation + pair expansion
# --------------------------------------------------------------------------- #


class REValidationError(ValueError):
    """Unparseable response — caller retries with a corrective message."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

#: Sentences with more entities than this are skipped for RE labeling —
#: pair count grows quadratically and long lists confuse the teacher.
MAX_ENTITIES_PER_SENTENCE = 8


def parse_re_response(
    raw_content: str, entities: list[tuple[str, str]]
) -> tuple[list[RETriple], list[str]]:
    """Parse + ground the triples against the provided entity list."""
    text = _FENCE_RE.sub("", raw_content or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise REValidationError(f"invalid JSON: {exc}") from exc
    try:
        parsed = SentenceRelations.model_validate(data)
    except Exception as exc:
        raise REValidationError(f"schema mismatch: {exc}") from exc

    known = {t.lower(): t for t, _ in entities}
    warnings: list[str] = []
    triples: list[RETriple] = []
    seen: set[tuple[str, str, str]] = set()

    for tri in parsed.relations:
        if tri.relation not in RELATION_TYPES:
            warnings.append(f"dropped unknown relation: {tri.relation!r}")
            continue
        subj = known.get(tri.subject.lower())
        obj = known.get(tri.object.lower())
        if subj is None or obj is None:
            warnings.append(
                f"dropped ungrounded triple: {tri.subject!r} -{tri.relation}-> {tri.object!r}"
            )
            continue
        if subj == obj:
            warnings.append(f"dropped self-relation on {subj!r}")
            continue
        key = (subj.lower(), tri.relation, obj.lower())
        if key in seen:
            continue
        seen.add(key)
        triples.append(RETriple(subject=subj, relation=tri.relation, object=obj))
    return triples, warnings


def expand_to_pairs(
    entities: list[tuple[str, str]],
    triples: list[RETriple],
) -> list[dict]:
    """All unordered entity pairs → labeled rows (positives + no_relation).

    Positive pairs keep the teacher's direction (subject first). Negative
    pairs get ``no_relation`` in canonical text order. The training
    notebook downsamples negatives — here we emit them all so the ratio
    is a dataset-build decision, not baked in.
    """
    by_pair: dict[frozenset[str], RETriple] = {}
    for tri in triples:
        by_pair.setdefault(frozenset((tri.subject.lower(), tri.object.lower())), tri)

    types = dict((t.lower(), ty) for t, ty in entities)
    rows: list[dict] = []
    for (a, a_type), (b, b_type) in combinations(entities, 2):
        tri = by_pair.get(frozenset((a.lower(), b.lower())))
        if tri is not None:
            rows.append(
                {
                    "subject": tri.subject,
                    "subject_type": types.get(tri.subject.lower(), ""),
                    "object": tri.object,
                    "object_type": types.get(tri.object.lower(), ""),
                    "relation": tri.relation,
                }
            )
        else:
            rows.append(
                {
                    "subject": a,
                    "subject_type": a_type,
                    "object": b,
                    "object_type": b_type,
                    "relation": NO_RELATION,
                }
            )
    return rows
