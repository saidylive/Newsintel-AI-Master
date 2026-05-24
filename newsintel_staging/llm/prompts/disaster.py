"""Pass-2 prompt for the ``disaster`` event type."""

from __future__ import annotations

from typing import Any

from ._pass2_common import COMMON_RULES, render_article

SYSTEM_PROMPT: str = f"""You are a strict JSON event extractor for NATURAL AND MAN-MADE DISASTERS.

An article has been pre-classified as containing at least one disaster.
Extract structured details for every distinct disaster event.

Per-event fields:
- disaster_subtype: one of flood | cyclone | earthquake | fire | landslide | storm | tsunami | drought | other.
- affected_count, death_count, injury_count, displaced_count: integer counts; null if not stated.
- damage_amount_text: verbatim amount string (e.g., "Tk 50 crore", "USD 2 million"), or null.
- damage_currency: ISO code or symbol (e.g., "BDT", "USD") if explicitly stated, else null.
- location_text: verbatim location (e.g., "Sirajganj district"), or null.
- event_date_text: verbatim date/time reference, or null.

DO NOT extract:
- Disease outbreaks, epidemics, pandemics, or public-health stories
  (dengue, COVID-19, cholera, malaria — these are NOT disasters).
- General climate-change commentary, financial-market drops, or policy debates.
- Accidents (single-vehicle, road, industrial — those are the 'accident' type).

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
    user = render_article(
        article_id=article_id,
        title=title,
        body=body,
        source=source,
        published_at=published_at,
    )
    user += f"\nReturn one DisasterPass2Output JSON object. Use article_id: {article_id}."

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
