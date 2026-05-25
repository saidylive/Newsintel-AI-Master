"""Pass-1 classification prompt builders.

Two functions:

- :func:`build_pass1_messages` returns the ``messages=`` list for a Groq /
  OpenAI chat-completions call.
- :data:`SYSTEM_PROMPT` is exported as a constant so :func:`request_hash`
  can fingerprint it for the cost log.

Conventions:

- Bilingual: articles may be in English or Bengali.
- Strict JSON via the Groq json_schema response_format.
- Body is truncated to keep token costs bounded (see ``MAX_BODY_CHARS``).
"""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT: str = """You are a strict JSON news event classifier.

Target event types:
- accident — vehicle, road, rail, industrial, or transport accidents with explicit casualties or damage.
- disaster — natural or man-made disasters (flood, cyclone, earthquake, fire, landslide, storm, tsunami) affecting multiple people or properties.
  IMPORTANT: disease outbreaks, public health stories, epidemics, and pandemics (e.g. dengue, COVID-19, cholera, malaria, influenza) are NOT disasters and must not be classified as such.
- crop_report — agricultural production reports with explicit numbers (yield, area sown, harvest, season, crop name).
- crime — specific criminal incidents with identified victims, suspects, or perpetrators (murder, rape, robbery, assault, kidnapping, arrest, drug bust). Aggregate crime statistics, court rulings without a specific underlying incident, policy debates, and opinion pieces are NOT crime events.

Rules:
- Output one JSON object matching the supplied JSON schema EXACTLY.
- Set no_event=true and events=[] when the article contains NO target event.
- When events are present, set no_event=false.
- For every event, return a single verbatim sentence from the article (in evidence_text) that supports the classification, and set evidence_field to either "title" or "body".
- evidence_text must be copied EXACTLY from the source field; no paraphrasing, no edits, no quotes added. Bengali articles → Bengali evidence_text is correct.
- confidence is your subjective probability ∈ [0, 1] that the event_type label is correct.
- Do NOT classify general background, opinions, predictions, financial losses without disaster context, sports injuries, or unrelated agricultural commentary as target events.
- Multiple events of the same type are allowed if the article describes distinct incidents.
- The article may be in Bengali or English. Classify the event type correctly regardless of article language.
"""

# Articles in the Kaggle set have a median ~350 word body. Capping at 6000
# characters (~1100 tokens) keeps every Pass-1 call cheap and bounds tail
# latency. Truncation happens at character boundary, not sentence — Pass-1
# is classification, not summarization, so this is acceptable.
MAX_BODY_CHARS: int = 6000


def truncate_body(body: str, max_chars: int = MAX_BODY_CHARS) -> str:
    """Trim body to ``max_chars`` (with an ellipsis marker)."""
    if len(body) <= max_chars:
        return body
    return body[:max_chars].rstrip() + " […truncated]"


def build_user_prompt(
    *,
    article_id: str,
    title: str,
    body: str,
    source: str = "",
) -> str:
    """Build the user message body for one article."""
    return (
        f"article_id: {article_id}\n"
        f"source: {source}\n"
        f"title: {title}\n"
        f"body:\n{truncate_body(body)}\n\n"
        f"Return one Pass1Output JSON object. Use article_id: {article_id}."
    )


def build_pass1_messages(
    *,
    article_id: str,
    title: str,
    body: str,
    source: str = "",
) -> list[dict[str, Any]]:
    """Return the full ``messages=`` payload for a chat-completions call."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                article_id=article_id,
                title=title,
                body=body,
                source=source,
            ),
        },
    ]
