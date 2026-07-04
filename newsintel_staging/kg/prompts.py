"""Prompts for joint NER + relation extraction (stage 14).

One system prompt for all event types; the user prompt embeds the
per-event-type relation vocabulary so a single schema-constrained call
returns both entities and relations.
"""

from __future__ import annotations

from typing import Any

from .schemas import INCIDENT_TOKEN, allowed_relations

SYSTEM_PROMPT = """You are an information-extraction engine for Bangladeshi news events. \
The text is Bengali, English, or mixed — handle both scripts natively and never transliterate.

Extract ENTITIES and RELATIONS from the event context you are given.

ENTITY RULES
- entity_type is one of: PERSON, ORGANIZATION, LOCATION, FACILITY, VEHICLE, WEAPON.
- COPY VERBATIM: mention and canonical MUST be copied character-for-character from the given text. \
NEVER translate between English and Bengali. English text => English entity. Bengali text => Bengali entity. \
If you cannot point to the exact characters in the text, do not output the entity.
- is_named=true ONLY for proper names (e.g. "Sheikh Hasina", "র‍্যাব-৭", "Dhaka Medical College Hospital").
- Generic references ("the accused", "a truck driver", "police", "এক নারী") are is_named=false. \
NEVER invent a name for them.
- canonical: the fullest form of the name appearing in the text, \
with honorific titles removed (Mr./Mrs./Dr./জনাব/বেগম). Keep name parts like "Md."/"মো." — they are part of the name.
- role: the entity's part in this event (victim, perpetrator, accused, official, responder, witness, owner) or null.
- Police units, courts, tribunals, ministries, parties, companies are ORGANIZATION. \
Hospitals, schools, bridges, markets, stations are FACILITY.

RELATION RULES
- Use ONLY relation names from the ALLOWED RELATIONS list given in the request.
- subject / object must be the exact canonical of an entity you extracted, or the literal token "INCIDENT".
- Participation points AT the incident: <person> victim_of INCIDENT, <person> accused_in INCIDENT.
- Agency relations point FROM the incident: INCIDENT investigated_by <organization>, INCIDENT responded_by <organization>.
- Entity-to-entity: <person> affiliated_with <organization>, <person> operated_by is wrong — <vehicle> operated_by <person>.
- evidence: copy the shortest snippet from the text that supports the relation.
- confidence: 1.0 only when the text states it explicitly; lower when inferred.

HONESTY
- Extract only what the text states. Do not use outside knowledge to add entities.
- When uncertain about a relation, either lower the confidence or omit it.
- An empty entities/relations list is a valid answer for thin text."""


def format_event_context(
    *,
    event_type: str,
    subtype: str | None,
    canonical_date: str | None,
    district: str | None,
    location_text: str | None,
    summary: str | None,
    member_summaries: list[str],
    evidence_texts: list[str],
    body_excerpt: str | None = None,
) -> str:
    """Render one incident's text bundle — shared by assemble + prompts.

    Kept as a single function so the notebook-01 bundle preview and the
    actual prompt sent in notebook-02 can never drift apart.
    """
    where = district or location_text or "unknown"
    lines: list[str] = [
        f"EVENT (type={event_type}, subtype={subtype or 'n/a'}, "
        f"date={canonical_date or 'unknown'}, location={where})",
    ]
    if summary:
        lines.append(f"SUMMARY: {summary}")

    uniq_members = [s for s in dict.fromkeys(member_summaries) if s and s != summary]
    if uniq_members:
        lines.append("MEMBER ARTICLE SUMMARIES:")
        lines.extend(f"- {s}" for s in uniq_members[:5])

    if evidence_texts:
        lines.append("EVIDENCE SENTENCES:")
        lines.extend(
            f"[{i}] {t}" for i, t in enumerate(dict.fromkeys(evidence_texts), 1)
        )

    if body_excerpt:
        lines.append("ARTICLE BODY EXCERPT:")
        lines.append(body_excerpt)

    return "\n".join(lines)


def build_user_prompt(event_type: str, bundle_text: str) -> str:
    """Assemble the final user message for one incident."""
    vocab = ", ".join(sorted(allowed_relations(event_type)))
    return (
        f"{bundle_text}\n\n"
        f"ALLOWED RELATIONS: {vocab}\n"
        f'Use "{INCIDENT_TOKEN}" to refer to this event itself.\n'
        "Extract all entities and relations now. Respond with JSON only."
    )


def build_messages(event_type: str, bundle_text: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(event_type, bundle_text)},
    ]
