"""Pass-2 prompt for the ``accident`` event type."""

from __future__ import annotations

from typing import Any

from ._pass2_common import COMMON_RULES, render_article

SYSTEM_PROMPT: str = f"""You are a strict JSON event extractor for ROAD, RAIL, INDUSTRIAL, MARINE, AIR, AND OTHER TRANSPORT ACCIDENTS.

An article has been pre-classified as containing at least one accident.
Extract structured details for every distinct accident described.

Per-event fields:
- accident_subtype: one of road | rail | industrial | marine | air | other.
- death_count, injury_count, missing_count: integer counts; null if not stated.
- vehicles_involved: list of vehicle types explicitly mentioned (e.g., ["bus", "truck"]).
  Empty list if none mentioned.
- location_text: verbatim location string (e.g., "Dhaka-Comilla highway"), or null.
- event_date_text: verbatim date/time reference (e.g., "yesterday", "Sunday morning"), or null.

DO NOT extract:
- General road-safety statistics, opinion pieces, or policy proposals.
- Casualties from armed conflict, war, or military action — those are NOT accidents.
- Disease deaths or natural-disaster deaths.

{COMMON_RULES}"""


def build_messages(
    *,
    article_id: str,
    title: str,
    body: str,
    source: str = "",
    published_at: str | None = None,
    regex_hints: dict | None = None,
) -> list[dict[str, Any]]:
    """Build the ``messages=`` payload for one Pass-2 accident call."""
    user = render_article(
        article_id=article_id,
        title=title,
        body=body,
        source=source,
        published_at=published_at,
    )
    user += f"\nReturn one AccidentPass2Output JSON object. Use article_id: {article_id}."

    # Optionally append regex-extracted count hints. The LLM is told to verify them.
    if regex_hints:
        from ._pass2_common import format_hint_block
        block = format_hint_block(regex_hints)
        if block:
            user = user + "\n\n" + block

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
