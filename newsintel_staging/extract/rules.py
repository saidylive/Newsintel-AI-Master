"""Regex count extractors for distilled-model event extraction.

Pulls numeric attributes (deaths / injuries / affected) out of a sentence in
both Bengali and English. Bengali news puts the count on EITHER side of the
verb — "৩ জন নিহত" (number first) and "নিহত ২" (keyword first) — so each field
carries patterns for both, number-first first (more specific).

Kept separate from ``newsintel_staging.pipeline.regex_extract`` on purpose: that
module feeds regex *hints* into the LLM Pass-2 output; this one is the standalone
rule extractor for the distilled-model pipeline.
"""
from __future__ import annotations

import re

from .normalize import norm

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BN_WORD_NUM = {"এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6,
               "সাত": 7, "আট": 8, "নয়": 9, "দশ": 10}


def parse_number(tok: str) -> int | None:
    tok = norm(tok).translate(BN_DIGITS)
    return int(tok) if tok.isdigit() else BN_WORD_NUM.get(tok)


NUM = r"([০-৯\d]+|" + "|".join(BN_WORD_NUM) + r")"

RULES: dict[str, list[str]] = {
    # number-first patterns run first (more specific); the keyword-first pattern
    # is tight — the number must immediately follow নিহত/মৃত্যু — so it can't grab
    # a nearby injury count ("নিহত ২, আহত ৫" → deaths 2, not 5).
    "deaths": [NUM + r"\s*(?:জন\s*)?(?:নিহত|মারা\s*গেছেন?|প্রাণ\s*হারিয়েছেন?)",
               NUM + r"\s*(?:people\s+)?(?:were\s+|was\s+|are\s+|is\s+)?(?:killed|dead|died)",
               r"(?:death\s+toll|killed|died)[^\d০-৯]{0,20}" + NUM,
               r"(?:নিহত|মৃত্যু|প্রাণহানি)\s*[:\-–]?\s*" + NUM + r"\s*(?:জন)?"],
    "injuries": [NUM + r"\s*(?:জন\s*)?আহত",
                 NUM + r"\s*(?:people\s+|others\s+)?(?:were\s+|was\s+)?injured",
                 r"(?:injured|hurt)[^\d০-৯]{0,20}" + NUM,
                 r"আহত\s*[:\-–]?\s*" + NUM + r"\s*(?:জন)?"],
    "affected": [NUM + r"\s*(?:জন|পরিবার)?\s*ক্ষতিগ্রস্ত",
                 NUM + r"\s*(?:people\s+|families\s+)?(?:were\s+|was\s+)?affected"],
}

_COMPILED = {field: [re.compile(p, re.IGNORECASE) for p in pats] for field, pats in RULES.items()}


def apply_rules(sentence: str) -> dict[str, int]:
    """Extract the first matching count per field from one sentence."""
    out: dict[str, int] = {}
    for field, patterns in _COMPILED.items():
        for pat in patterns:
            m = pat.search(sentence)
            if m:
                val = parse_number(m.group(1))
                if val is not None:
                    out[field] = val
                    break
    return out
