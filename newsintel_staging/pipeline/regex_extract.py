"""Stage C-β — regex pre-extraction of numeric counts.

Cheap pattern-based extraction of the count fields each Pass-2 schema
defines (``death_count``, ``injury_count``, ``arrested_count``,
``area_hectares``, …). Runs locally + free in <1 ms per article.

Used by ``Pass2Client.extract()`` in two places:

1. **Pre-extract** → pass as hints into the LLM prompt. The LLM can
   override or accept (the prompt rules require it to use explicit
   numbers, so it'll usually accept).
2. **Post-merge** → if the LLM leaves a count as ``null`` but regex
   found a value, the merged event gets the regex value. This is the
   main quality lever — LLMs are often too cautious about lifting
   numbers from prose.

Pattern philosophy
------------------

- **Recall-tuned**, not precision-tuned. False positives are OK because
  the LLM still gets the full article body and can correct.
- English only.
- Digits only, not number words ("three killed" is a Pass-2 prompt
  signal, not a regex hit — too much false-positive risk).
- Greedy: take the FIRST match per pattern. Multi-event articles
  (the "Highway Police listicle" case) are handled at the LLM layer,
  not here.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Pattern

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Patterns — keyed by (event_type, field_name) → list of regex
# --------------------------------------------------------------------------- #


def _re(pat: str) -> Pattern[str]:
    return re.compile(pat, re.IGNORECASE)


# Common helpers — comma-separated numbers like "1,250"
_NUM = r"(\d{1,3}(?:,\d{3})+|\d+)"
_NUM_F = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"


# Per-(event_type, field) patterns — each pattern's group(1) is the number.
COUNT_PATTERNS: dict[tuple[str, str], list[Pattern[str]]] = {
    # ------------ accident ------------ #
    ("accident", "death_count"): [
        _re(rf"{_NUM}\s+(?:were\s+|people\s+|persons?\s+)?(?:killed|dead|died|perished)"),
        _re(rf"(?:killed|dead|died)\s+{_NUM}"),
        _re(rf"{_NUM}\s+(?:fatalit|casualt)"),
        _re(rf"(?:death\s+toll(?:\s+rose)?\s+to|killing)\s+{_NUM}"),
    ],
    ("accident", "injury_count"): [
        _re(rf"{_NUM}\s+(?:were\s+|people\s+|others?\s+)?(?:injured|wounded|hurt)"),
        _re(rf"(?:injured|wounded|hurt)\s+{_NUM}"),
    ],
    ("accident", "missing_count"): [
        # Allow up to 3 interstitial words ("5 are still missing", "5 were reported missing")
        _re(rf"{_NUM}\s+(?:\w+\s+){{0,3}}(?:missing|unaccounted)"),
    ],

    # ------------ disaster ------------ #
    ("disaster", "affected_count"): [
        _re(rf"{_NUM}\s+(?:people|families|residents|villagers|households)\s+(?:were\s+)?(?:affected|impacted|stranded|marooned)"),
        _re(rf"(?:affected|impacted|stranded)\s+(?:about|nearly|over|more\s+than)?\s*{_NUM}\s+(?:people|families|residents)"),
    ],
    ("disaster", "death_count"): [
        # Reuse accident-style patterns; floods/cyclones kill the same way news writers describe.
        _re(rf"{_NUM}\s+(?:were\s+|people\s+|persons?\s+)?(?:killed|dead|died|perished|drowned)"),
        _re(rf"(?:death\s+toll(?:\s+rose)?\s+to|killing)\s+{_NUM}"),
    ],
    ("disaster", "injury_count"): [
        _re(rf"{_NUM}\s+(?:were\s+)?(?:injured|wounded|hurt)"),
    ],
    ("disaster", "displaced_count"): [
        # Allow up to 3 interstitial words ("2,500 families were displaced")
        _re(rf"{_NUM}\s+(?:\w+\s+){{0,3}}(?:displaced|evacuated|relocated)"),
    ],

    # ------------ crime ------------ #
    ("crime", "victim_count"): [
        _re(rf"{_NUM}\s+(?:were\s+)?(?:victims?|raped|abducted|kidnapped)"),
    ],
    ("crime", "suspect_count"): [
        _re(rf"{_NUM}\s+(?:suspects?|robbers?|attackers?|assailants?|gunmen|criminals?|kidnappers?)"),
        _re(rf"(?:gang|group)\s+of\s+{_NUM}"),
    ],
    ("crime", "arrested_count"): [
        _re(rf"{_NUM}\s+(?:were\s+|persons?\s+|people\s+|suspects?\s+|men\s+|women\s+)?(?:arrested|detained|nabbed|apprehended|held)"),
        _re(rf"(?:arrested|detained|nabbed|apprehended)\s+{_NUM}"),
    ],

    # ------------ crop_report ------------ #
    ("crop_report", "area_hectares"): [
        _re(rf"{_NUM_F}\s+hectares?"),
    ],
    ("crop_report", "yield_value"): [
        _re(rf"yield\s+(?:of|at|reached?)\s+{_NUM_F}"),
        _re(rf"production\s+(?:of|reached?)\s+{_NUM_F}"),
    ],
    ("crop_report", "production_year"): [
        _re(r"\b(20\d{2})\b\s+(?:season|harvest|crop|production)"),
        _re(r"(?:season|harvest|crop|production)\s+(?:of|in)?\s*(20\d{2})\b"),
    ],
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _to_number(text: str) -> float | None:
    """Parse '1,250' or '1.5' to a float; None on failure."""
    if text is None:
        return None
    s = str(text).replace(",", "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_counts_for_type(text: str, event_type: str) -> dict[str, float]:
    """Run regex extractors against ``text`` for an event_type's fields.

    Returns ``{field_name: value}`` — only fields that matched at least
    one pattern are present (so the LLM-hint dict stays compact).
    Values are floats so disaster/crop-report decimals are preserved
    (callers can cast to int where appropriate).
    """
    if not text:
        return {}
    out: dict[str, float] = {}
    for (et, field), patterns in COUNT_PATTERNS.items():
        if et != event_type:
            continue
        for pat in patterns:
            m = pat.search(text)
            if m:
                val = _to_number(m.group(1))
                if val is not None:
                    out[field] = val
                    break  # first match wins per field
    return out


def merge_regex_hints_into_event(event: dict[str, Any], hints: dict[str, float]) -> dict[str, Any]:
    """For each hint field, fill the event ONLY if the LLM left it null.

    Returns a new dict; doesn't mutate the input. The LLM's own
    extractions always win — regex is the safety net for missed values.
    """
    out = dict(event)
    for field_name, value in hints.items():
        if out.get(field_name) is None:
            # Cast to int for integer-typed fields (everything except hectares/yield/year).
            int_fields = {
                "death_count", "injury_count", "missing_count",
                "affected_count", "displaced_count",
                "victim_count", "suspect_count", "arrested_count",
                "production_year",
            }
            if field_name in int_fields:
                try:
                    out[field_name] = int(value)
                except (TypeError, ValueError):
                    continue
            else:
                out[field_name] = value
    return out


# Prompt formatting lives in ``newsintel_staging.llm.prompts._pass2_common``
# (``format_hint_block``). regex_extract stays purely data-extraction.
