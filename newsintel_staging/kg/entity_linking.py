"""Entity linking — surface form → canonical entity name.

Ported from ``notebooks/colab_generic_ie/src/nb06_kg_builder_and_entity_linking.py``
so batch notebooks, the KG builders, and tests share ONE implementation instead
of copy-pasting the alias tables.

Three linking layers, cheapest first:

1. **Alias lookup** (nb06) — Bangla↔English + spelling variants
   (``ঢাকা``/``chittagong`` → ``Dhaka``/``Chattogram``). Canonical is English.
2. **Bangla suffix strip** (nb06) — inflected surfaces retry after dropping a
   case ending (``ঢাকায়`` → ``ঢাকা`` → ``Dhaka``).
3. **Canonical case-index + repeated-token collapse** (added here) — nb06's
   tables have no English lowercase keys, so ``SYLHET`` and ``Sylhet SYLHET``
   survived as separate graph nodes. Both now fold onto the known canonical.

Layer 3 only ever maps onto a name already known from the alias/gazetteer
tables, so it cannot invent merges between unrelated entities.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

# --------------------------------------------------------------------------- #
# Tables (verbatim from nb06 — data, not code; extend freely)
# --------------------------------------------------------------------------- #

GAZETTEERS: dict[str, list[str]] = {
    "locations": ["Dhaka", "Chattogram", "Chittagong", "Sylhet", "Rajshahi", "Khulna",
                  "Barishal", "Barisal", "Rangpur", "Mymensingh", "Savar", "Gazipur",
                  "Narayanganj", "Cox's Bazar", "ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী",
                  "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "সাভার", "গাজীপুর"],
    "vehicles": ["বাস", "ট্রাক", "মোটরসাইকেল", "প্রাইভেটকার", "অটোরিকশা",
                 "bus", "truck", "motorcycle", "car", "auto-rickshaw"],
    "crops": ["ধান", "আমন", "বোরো", "আউশ", "পাট", "গম", "আলু",
              "rice", "wheat", "jute", "potato", "paddy"],
    "crime_types": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "প্রতারণা", "মাদক",
                    "murder", "theft", "robbery", "rape", "fraud", "drug"],
    "disaster_types": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন",
                       "flood", "cyclone", "fire", "earthquake", "river erosion"],
    "organizations": ["Bangladesh Police", "RAB", "Fire Service", "BRTA",
                      "বাংলাদেশ পুলিশ", "র‍্যাব", "ফায়ার সার্ভিস"],
}

#: alias → canonical (Bangla↔English + spelling variants). Canonical = English.
ALIASES: dict[str, str] = {
    "ঢাকা": "Dhaka", "চট্টগ্রাম": "Chattogram", "chittagong": "Chattogram",
    "সিলেট": "Sylhet", "রাজশাহী": "Rajshahi", "খুলনা": "Khulna",
    "বরিশাল": "Barishal", "barisal": "Barishal", "রংপুর": "Rangpur",
    "ময়মনসিংহ": "Mymensingh", "সাভার": "Savar", "গাজীপুর": "Gazipur",
    "বাস": "bus", "ট্রাক": "truck", "মোটরসাইকেল": "motorcycle",
    "প্রাইভেটকার": "car", "অটোরিকশা": "auto-rickshaw",
    "ধান": "rice", "paddy": "rice", "আমন": "aman rice", "বোরো": "boro rice",
    "আউশ": "aus rice", "পাট": "jute", "গম": "wheat", "আলু": "potato",
    "বন্যা": "flood", "ঘূর্ণিঝড়": "cyclone", "অগ্নিকাণ্ড": "fire",
    "ভূমিকম্প": "earthquake", "নদীভাঙন": "river erosion",
    "হত্যা": "murder", "চুরি": "theft", "ডাকাতি": "robbery", "ধর্ষণ": "rape",
    "প্রতারণা": "fraud", "মাদক": "drug",
    "বাংলাদেশ পুলিশ": "Bangladesh Police", "র‍্যাব": "RAB",
    "ফায়ার সার্ভিস": "Fire Service",
}

#: upazila/city → district/division (placeholder; see newsintel_staging/geo)
LOCATION_PARENT: dict[str, str] = {
    "Savar": "Dhaka", "Gazipur": "Dhaka", "Narayanganj": "Dhaka",
    "Cox's Bazar": "Chattogram",
}

BANGLA_SUFFIXES = ["ের", "তে", "কে", "ে", "য়", "র"]   # longest first


def norm(s) -> str:
    """NFC-normalize and collapse whitespace runs (incl. embedded newlines)."""
    return " ".join(unicodedata.normalize("NFC", str(s)).split())


# --------------------------------------------------------------------------- #
# Canonical index (layer 3)
# --------------------------------------------------------------------------- #

def _build_canonical_index() -> dict[str, str]:
    """casefolded name → canonical spelling, from alias VALUES + gazetteers.

    Only names the tables already vouch for enter the index, so folding is
    conservative: ``SYLHET`` → ``Sylhet``, never ``Foo`` → ``Bar``.
    """
    index: dict[str, str] = {}
    for canon in ALIASES.values():
        index.setdefault(canon.casefold(), canon)
    for names in GAZETTEERS.values():
        for name in names:
            # An alias key (e.g. "Chittagong") must resolve to its canonical,
            # not to itself — check ALIASES first.
            resolved = ALIASES.get(name, ALIASES.get(name.casefold(), name))
            index.setdefault(name.casefold(), resolved)
    return index


CANONICAL_INDEX: dict[str, str] = _build_canonical_index()


def load_wikidata_aliases(csv_path: Path | str) -> int:
    """Merge notebook-01's Wikidata seed into the alias table. Returns rows added."""
    path = Path(csv_path)
    if not path.exists():
        return 0
    import pandas as pd
    added = 0
    for _, row in pd.read_csv(path).iterrows():
        alias, name = norm(row["alias"]), norm(row["name"])
        if alias and name and alias not in ALIASES:
            ALIASES[alias] = name
            added += 1
    CANONICAL_INDEX.update(_build_canonical_index())
    return added


# --------------------------------------------------------------------------- #
# Linking
# --------------------------------------------------------------------------- #

_TOKEN_SPLIT = re.compile(r"\s+")


def _collapse_repeated_tokens(s: str) -> str:
    """``"Sylhet SYLHET"`` → ``"Sylhet"``.

    Headline+dateline concatenation ("Sylhet\\nSYLHET") repeats a name in two
    cases; after whitespace-normalization it looks like one multi-word entity.
    Only ADJACENT case-insensitive duplicates collapse, so genuine multi-word
    names ("Cox's Bazar", "Bangladesh Police") are untouched.
    """
    out: list[str] = []
    for tok in _TOKEN_SPLIT.split(s):
        if out and tok.casefold() == out[-1].casefold():
            continue
        out.append(tok)
    return " ".join(out)


def link_entity(surface) -> str:
    """Surface form → canonical entity name.

    Layers: NFC+whitespace normalize → repeated-token collapse → alias lookup
    → Bangla suffix strip + retry → canonical case-index → unchanged.
    """
    s = norm(surface)
    if not s:
        return ""
    s = _collapse_repeated_tokens(s)

    # 1. alias lookup (exact, then lowercase) — nb06
    for cand in (s, s.lower()):
        if cand in ALIASES:
            return ALIASES[cand]

    # 2. Bangla suffix strip + retry — nb06
    for suf in sorted(BANGLA_SUFFIXES, key=len, reverse=True):
        if s.endswith(suf) and len(s) - len(suf) >= 2:
            stripped = s[: -len(suf)]
            if stripped in ALIASES:
                return ALIASES[stripped]
            hit = CANONICAL_INDEX.get(stripped.casefold())
            if hit:
                return hit

    # 3. canonical case-index (added): SYLHET → Sylhet
    hit = CANONICAL_INDEX.get(s.casefold())
    if hit:
        return hit

    return s


def location_parent(name: str) -> str | None:
    """Parent admin unit for a canonical location, if known."""
    return LOCATION_PARENT.get(link_entity(name))
