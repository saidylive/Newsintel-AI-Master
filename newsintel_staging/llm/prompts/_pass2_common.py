"""Pieces shared by every per-type Pass-2 prompt."""

from __future__ import annotations

# Same character cap as Pass-1 — Pass-2 reasoning fits comfortably in this budget.
MAX_BODY_CHARS: int = 6000


COMMON_RULES: str = """\
Rules:
- Output one JSON object matching the supplied JSON schema EXACTLY.
- Extract zero, one, or many events from the article — one per distinct incident.
- For every numeric field (counts, amounts), set a value ONLY when the article
  states an explicit number. Otherwise use null. NEVER estimate or guess.
- location_text: if the article is in Bengali, translate the location to its
  English/romanized name (e.g. ঢাকা → Dhaka, চট্টগ্রাম → Chittagong). Leave null
  if no specific location is stated.
- event_date_text: translate to English if the article is in Bengali (e.g.
  "গতকাল রবিবার" → "yesterday Sunday"). Leave null if no date is stated.
- summary is a 1-2 sentence neutral re-statement of the event IN ENGLISH, regardless
  of the article language.
- evidence_spans MUST contain at least one verbatim quote from the article.
  Each entry is {"field": "title"|"body", "text": "<verbatim sentence>"}.
  For Bengali articles the verbatim text must remain in Bengali script.
- evidence_text strings must be copied EXACTLY from the source field —
  no paraphrasing, no edits, no quotes added or removed.
- confidence is your subjective probability ∈ [0, 1] that the extraction is correct.
- If, on closer inspection, the article does NOT actually describe a target event,
  return {"article_id": "...", "events": []}.
- The article may be in Bengali or English. Extract events correctly regardless of
  article language; output all non-evidence fields in English.
"""


def truncate_body(body: str, max_chars: int = MAX_BODY_CHARS) -> str:
    """Trim body to ``max_chars`` (with an ellipsis marker)."""
    if len(body) <= max_chars:
        return body
    return body[:max_chars].rstrip() + " […truncated]"


def format_hint_block(hints: dict[str, float] | None) -> str:
    """Render a regex-extracted hint dict as a compact bullet list for the LLM prompt.

    Returns an empty string when there are no hints, so callers can inline it
    unconditionally. The phrasing tells the LLM these are CANDIDATES to verify,
    not authoritative — the article body still wins on conflicts.
    """
    if not hints:
        return ""
    lines = [
        "Pre-extracted candidate counts (regex hints — use ONLY if the article supports each):",
    ]
    for field, val in sorted(hints.items()):
        v_str = str(int(val)) if val == int(val) else str(val)
        lines.append(f"  - {field}: {v_str}")
    return "\n".join(lines)


def render_article(
    *,
    article_id: str,
    title: str,
    body: str,
    source: str,
    published_at: str | None = None,
) -> str:
    """Standard article block all Pass-2 prompts feed to the LLM."""
    return (
        f"article_id: {article_id}\n"
        f"source: {source}\n"
        f"published_at: {published_at or ''}\n"
        f"title: {title}\n"
        f"body:\n{truncate_body(body)}\n"
    )
