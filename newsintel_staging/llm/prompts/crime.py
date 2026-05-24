"""Pass-2 prompt for the ``crime`` event type."""

from __future__ import annotations

from typing import Any

from ._pass2_common import COMMON_RULES, render_article

SYSTEM_PROMPT: str = f"""You are a strict JSON event extractor for SPECIFIC CRIMINAL INCIDENTS.

An article has been pre-classified as containing at least one crime incident.
Extract structured details for every distinct crime described.

crime_subtype — pick the SINGLE best fit using these definitions:

- murder      — intentional, unlawful killing of a person. NOT accidental
                deaths, war casualties, or deaths from disease.
- rape        — sexual assault, including gang rape.
- robbery     — taking property using force, violence, threats, weapons, or
                ambush. Includes armed robbery, mugging, dacoity, looting
                from victims, highway hold-ups, attacks on premises where
                items are taken by force. If force or attack is involved,
                it is ROBBERY, not theft.
- assault     — physical attack where theft is NOT the primary motive
                (mob attack, beating, fight, acid attack).
- kidnapping  — unlawful abduction and detention of a person, including
                hostage-taking and trafficking.
- arrest      — police taking a SPECIFIC named person into custody for a
                SPECIFIC named crime. NOT routine political arrests or
                preventive detentions without a named offense.
- drug_bust   — police seizure of drugs OR arrest of drug traffickers/dealers.
- theft       — taking property WITHOUT force, violence, threats, or attack.
                Includes pickpocketing, burglary of empty premises,
                shoplifting, fraud, embezzlement. If anyone was attacked,
                threatened, or the premises was raided/stormed with people
                present, classify as ROBBERY instead.
- other       — terrorism, arson (when not a disaster), human trafficking,
                cybercrime, or any specific crime that does not fit above.

Per-event fields:
- victim_count, suspect_count, arrested_count: integer counts; null if not stated.
- weapons: list of weapons/instruments explicitly mentioned (e.g., ["firearm", "knife"]).
  Empty list if none.
- location_text: verbatim location (e.g., "Mirzapur in Tangail"), or null.
- event_date_text: verbatim date/time (e.g., "On February 17", "early today"), or null.

DO NOT extract:
- Aggregate crime statistics ("5,600 children raped in 10 years") as a single event —
  only extract specific named incidents.
- Political arrests without an underlying crime, OR commentary about arrests
  (e.g., "EC demands arrests be stopped").
- Court rulings without a specific underlying incident.
- Diplomatic statements about arrests in other countries.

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
    user += f"\nReturn one CrimePass2Output JSON object. Use article_id: {article_id}."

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
