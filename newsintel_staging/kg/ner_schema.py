"""Sentence-level NER annotation contract (distillation track, Phase 1).

The LLM acts as a *teacher annotator*: it labels evidence sentences with
typed entity spans, and those labels train an XLM-R student that runs on
whole articles for free. Grounding rule: every entity text must appear
verbatim in the sentence, or it is dropped — this is what makes BIO
conversion possible and kills hallucinations.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------- #
# Entity taxonomy (13 types)
# --------------------------------------------------------------------------- #

NER_ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "DISTRICT",
    "ROAD",
    "HOSPITAL",
    "VEHICLE",
    "EVENT",
    "DATE",
    "TIME",
    "NUMBER",
    "WEATHER",
    "CROP",
)

#: Short definitions embedded in the prompt — clearer than names alone,
#: especially for a 7B teacher model.
ENTITY_TYPE_GUIDE: dict[str, str] = {
    "PERSON": "named or described person (Sheikh Rahim, বাসচালক)",
    "ORGANIZATION": "police unit, court, ministry, company, NGO (র‍্যাব-৭, Dhaka tribunal)",
    "LOCATION": "any place not covered by DISTRICT/ROAD/HOSPITAL (Gabtoli, চট্টগ্রাম বন্দর)",
    "DISTRICT": "Bangladeshi district / upazila name (Gaibandha, রাঙামাটি)",
    "ROAD": "road, highway, bridge (Dhaka-Aricha highway, যমুনা সেতু)",
    "HOSPITAL": "hospital, clinic, medical college (ঢাকা মেডিকেল কলেজ হাসপাতাল)",
    "VEHICLE": "vehicle involved (bus, truck, অটোরিকশা, লঞ্চ)",
    "EVENT": "the event trigger word/phrase (collision, সংঘর্ষ, ডাকাতি, বন্যা)",
    "DATE": "calendar date or day reference (Friday, ৩ জুলাই, yesterday)",
    "TIME": "clock time or part of day (সকাল ১০টা, at night)",
    "NUMBER": "count of people/things affected (three, ১১ জন, 64)",
    "WEATHER": "weather condition (dense fog, ভারী বৃষ্টি, heatwave)",
    "CROP": "crop or agricultural product (paddy, আমন ধান, potato)",
}

# --------------------------------------------------------------------------- #
# LLM response model
# --------------------------------------------------------------------------- #


class NEREntity(BaseModel):
    text: str = Field(description="Exact substring copied from the sentence")
    type: Literal[
        "PERSON", "ORGANIZATION", "LOCATION", "DISTRICT", "ROAD", "HOSPITAL",
        "VEHICLE", "EVENT", "DATE", "TIME", "NUMBER", "WEATHER", "CROP",
    ]

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class SentenceEntities(BaseModel):
    """Schema handed to the LLM (``format=`` / ``response_format``)."""

    entities: list[NEREntity] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

NER_SYSTEM_PROMPT = (
    "You are an expert named-entity annotator for Bangladeshi news text "
    "(Bengali, English, or mixed).\n\n"
    "Label every entity in the sentence using EXACTLY these types:\n"
    + "\n".join(f"- {t}: {d}" for t, d in ENTITY_TYPE_GUIDE.items())
    + "\n\nRULES\n"
    "- COPY VERBATIM: 'text' must be an exact substring of the sentence, "
    "character-for-character. Never translate, never paraphrase, never fix spelling.\n"
    "- Prefer the most specific type: a district name is DISTRICT (not LOCATION); "
    "a hospital is HOSPITAL (not ORGANIZATION).\n"
    "- NUMBER only for counts tied to the event (casualties, injured, houses damaged) — "
    "not ages, not money.\n"
    "- Do not tag pronouns.\n"
    "- An empty list is correct when the sentence has no entities.\n"
    "Respond with JSON only."
)


def build_ner_messages(sentence: str) -> list[dict]:
    return [
        {"role": "system", "content": NER_SYSTEM_PROMPT},
        {"role": "user", "content": f"SENTENCE: {sentence}\n\nExtract the entities now."},
    ]


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


class NERValidationError(ValueError):
    """Raised when the response can't be parsed at all (triggers retry)."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_ner_response(
    raw_content: str, sentence: str
) -> tuple[list[NEREntity], list[str]]:
    """Parse + ground the annotation. Ungrounded entities are dropped.

    Returns ``(entities, warnings)``. Raises :class:`NERValidationError`
    on unparseable JSON so the caller can retry with a corrective message.
    """
    text = _FENCE_RE.sub("", raw_content or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise NERValidationError(f"invalid JSON: {exc}") from exc
    try:
        parsed = SentenceEntities.model_validate(data)
    except Exception as exc:
        raise NERValidationError(f"schema mismatch: {exc}") from exc

    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    grounded: list[NEREntity] = []
    for ent in parsed.entities:
        if not ent.text:
            continue
        # Grounding: exact substring, else case-insensitive (Latin text).
        if ent.text not in sentence and ent.text.lower() not in sentence.lower():
            warnings.append(f"dropped ungrounded entity: {ent.text!r} ({ent.type})")
            continue
        key = (ent.type, ent.text.lower())
        if key in seen:
            continue
        seen.add(key)
        grounded.append(ent)
    return grounded, warnings
