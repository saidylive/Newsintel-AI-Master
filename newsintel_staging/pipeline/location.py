"""Stage 09 — resolve free-text location strings to GeoNames features.

No LLM calls. For every verified event with a non-empty ``location_text``,
look it up against the bundled Bangladesh gazetteer and attach a
:class:`LocationMention`.

The notebook (``09_location_resolution.ipynb``) is the thin driver. This
module provides the batch helper + a small report.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from newsintel_staging.geo.gazetteer import BD_BBOX, Gazetteer
from newsintel_staging.schemas.base import LocationMention

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Foreign-location pre-filter
# --------------------------------------------------------------------------- #
# Bangladesh's gazetteer contains place names identical to foreign locations:
# e.g. "Italy" (a union in Munshiganj) and "Uttar" (many BD villages meaning
# "north"). When the LLM emits a foreign location_text the tokeniser would
# still find one of these short tokens and return a bogus Bangladesh match.
#
# Strategy: if the raw location_text contains a known foreign country / region
# name (as a whole word) AND no Bangladesh-specific admin qualifier, skip the
# gazetteer lookup entirely and mark the mention as "foreign_location".

_FOREIGN_INDICATORS: frozenset[str] = frozenset({
    # South Asia (not Bangladesh)
    "india", "indian", "pakistan", "pakistani", "nepal", "nepali",
    "bhutan", "myanmar", "burmese", "afghanistan", "maldives",
    # Indian state indicators — "Pradesh" uniquely identifies Indian states
    "pradesh", "maharashtra", "gujarat", "rajasthan", "karnataka",
    "kerala", "punjab", "haryana", "bihar", "jharkhand", "odisha",
    "assam", "meghalaya", "manipur", "nagaland", "tripura", "mizoram",
    "arunachal", "sikkim", "uttarakhand", "himachal", "kashmir", "delhi",
    # Europe
    "italy", "italian", "france", "french", "germany", "german",
    "spain", "spanish", "portugal", "greece", "greek", "netherlands",
    "belgium", "austria", "switzerland", "sweden", "norway", "denmark",
    "finland", "poland", "czech", "hungary", "romania", "bulgaria",
    "ukraine", "ukrainian", "russia", "russian", "belarus",
    "england", "english", "britain", "british", "scotland", "wales",
    "ireland", "iceland",
    # Americas
    "america", "american", "canada", "canadian",
    "mexico", "brazil", "argentina", "colombia", "venezuela", "peru", "chile",
    # Middle East / Africa
    "israel", "israeli", "palestine", "palestinian",
    "iran", "iranian", "iraq", "iraqi", "turkey", "turkish",
    "saudi", "arabia", "arabian", "dubai", "emirati",
    "egypt", "egyptian", "libya", "syria", "syrian", "lebanon", "jordan", "yemen",
    "nigeria", "kenya", "ethiopia", "ghana",
    # East / Southeast Asia
    "china", "chinese", "japan", "japanese", "korea", "korean",
    "vietnam", "vietnamese", "thailand", "thai", "indonesia", "indonesian",
    "malaysia", "malaysian", "singapore", "philippines",
    # Oceania
    "australia", "australian", "zealand",
})

# Multi-word foreign phrases (checked as substrings on the lowercased text).
_FOREIGN_PHRASES: tuple[str, ...] = (
    "sri lanka", "south africa", "new zealand", "saudi arabia",
    "united states", "united kingdom", "uttar pradesh", "madhya pradesh",
    "andhra pradesh", "himachal pradesh", "arunachal pradesh",
)

# Bangladesh-specific administrative qualifiers. If any of these appear in the
# location text alongside a foreign-looking token, we assume the location IS in
# Bangladesh (e.g. "Italy Union, Munshiganj" — "Italy" is a real BD union).
_BD_ADMIN_QUALIFIERS: frozenset[str] = frozenset({
    "upazila", "thana", "sadar", "pourashava", "municipality",
    "mouza", "union", "parishad",
    # Alternate spellings
    "upazilla",
})

_TOKENIZE_RE = re.compile(r"[^\w\s]")


def _is_foreign_location(text: str) -> bool:
    """Return True if *text* appears to be a non-Bangladesh location.

    Checks for foreign country/region tokens while allowing through strings
    that also contain Bangladesh administrative qualifiers (e.g.
    "Italy Union, Munshiganj" should still be geocoded).
    """
    lower = text.lower()
    tokens = set(_TOKENIZE_RE.sub(" ", lower).split())

    # If any BD admin qualifier is present, trust the gazetteer.
    if tokens & _BD_ADMIN_QUALIFIERS:
        return False

    # Single-token foreign indicators.
    if tokens & _FOREIGN_INDICATORS:
        return True

    # Multi-word phrases.
    for phrase in _FOREIGN_PHRASES:
        if phrase in lower:
            return True

    return False


# --------------------------------------------------------------------------- #
# Bengali → English place-name lookup
# --------------------------------------------------------------------------- #

# All 8 divisions and all 64 districts of Bangladesh, plus major city areas.
# Used as a pre-processing step before the gazetteer so Bengali-script
# location_text values (which the LLM may still emit despite English-output
# instructions) resolve correctly.
_BN_PLACE_MAP: dict[str, str] = {
    # Divisions
    "ঢাকা": "Dhaka", "চট্টগ্রাম": "Chittagong", "রাজশাহী": "Rajshahi",
    "খুলনা": "Khulna", "বরিশাল": "Barisal", "সিলেট": "Sylhet",
    "রংপুর": "Rangpur", "ময়মনসিংহ": "Mymensingh",
    # Dhaka division districts
    "গাজীপুর": "Gazipur", "নারায়ণগঞ্জ": "Narayanganj", "টাঙ্গাইল": "Tangail",
    "কিশোরগঞ্জ": "Kishoreganj", "নেত্রকোনা": "Netrokona", "জামালপুর": "Jamalpur",
    "শেরপুর": "Sherpur", "মানিকগঞ্জ": "Manikganj", "মুন্সিগঞ্জ": "Munshiganj",
    "নরসিংদী": "Narsingdi", "ফরিদপুর": "Faridpur", "গোপালগঞ্জ": "Gopalganj",
    "মাদারীপুর": "Madaripur", "রাজবাড়ী": "Rajbari", "শরীয়তপুর": "Shariatpur",
    # Chittagong division districts
    "কুমিল্লা": "Comilla", "ব্রাহ্মণবাড়িয়া": "Brahmanbaria", "চাঁদপুর": "Chandpur",
    "লক্ষ্মীপুর": "Lakshmipur", "নোয়াখালী": "Noakhali", "ফেনী": "Feni",
    "কক্সবাজার": "Cox's Bazar", "রাঙ্গামাটি": "Rangamati",
    "খাগড়াছড়ি": "Khagrachhari", "বান্দরবান": "Bandarban",
    # Rajshahi division districts
    "চাঁপাইনবাবগঞ্জ": "Chapai Nawabganj", "নওগাঁ": "Naogaon", "নাটোর": "Natore",
    "পাবনা": "Pabna", "সিরাজগঞ্জ": "Sirajganj", "বগুড়া": "Bogra",
    "জয়পুরহাট": "Joypurhat",
    # Rangpur division districts
    "কুড়িগ্রাম": "Kurigram", "গাইবান্ধা": "Gaibandha", "নীলফামারী": "Nilphamari",
    "দিনাজপুর": "Dinajpur", "ঠাকুরগাঁও": "Thakurgaon", "পঞ্চগড়": "Panchagarh",
    "লালমনিরহাট": "Lalmonirhat",
    # Khulna division districts
    "বাগেরহাট": "Bagerhat", "সাতক্ষীরা": "Satkhira", "যশোর": "Jessore",
    "নড়াইল": "Narail", "ঝিনাইদহ": "Jhenaidah", "মাগুরা": "Magura",
    "কুষ্টিয়া": "Kushtia", "মেহেরপুর": "Meherpur", "চুয়াডাঙ্গা": "Chuadanga",
    # Barisal division districts
    "পটুয়াখালী": "Patuakhali", "বরগুনা": "Barguna", "ভোলা": "Bhola",
    "ঝালকাঠি": "Jhalokati", "পিরোজপুর": "Pirojpur",
    # Sylhet division districts
    "মৌলভীবাজার": "Moulvibazar", "হবিগঞ্জ": "Habiganj", "সুনামগঞ্জ": "Sunamganj",
    # Mymensingh division districts (split from Dhaka in 2015). Netrokona is
    # listed with the Dhaka-division block above, from before the 2015 split.
    # Major city areas / upazilas commonly seen in news
    "মিরপুর": "Mirpur", "মোহাম্মদপুর": "Mohammadpur", "উত্তরা": "Uttara",
    "গুলশান": "Gulshan", "বনানী": "Banani", "মতিঝিল": "Motijheel",
    "পুরান ঢাকা": "Old Dhaka", "সাভার": "Savar", "কেরানীগঞ্জ": "Keraniganj",
    "আশুলিয়া": "Ashulia", "টঙ্গী": "Tongi",
}


def normalize_bn_location(text: str) -> str:
    """Translate Bengali-script place names to English before gazetteer lookup.

    Strategy:
    1. Full-string match — return the mapped English name directly.
    2. Token-by-token — replace each Bengali token found in the map,
       return the (partially) translated string.
    3. No match — return the original text unchanged.
    """
    stripped = text.strip()
    # 1. Exact full match
    if stripped in _BN_PLACE_MAP:
        return _BN_PLACE_MAP[stripped]
    # 2. Token replacement — handles "ঢাকা-কুমিল্লা মহাসড়ক" → "Dhaka-Comilla মহাসড়ক"
    result = stripped
    for bn, en in _BN_PLACE_MAP.items():
        if bn in result:
            result = result.replace(bn, en)
    # If the result still contains Bengali script after replacement, return the
    # partially translated version; the gazetteer may still extract useful tokens.
    return result


@dataclass(slots=True, frozen=True)
class LocationReport:
    """Counts emitted alongside the located parquet."""

    input_events: int
    events_with_location_text: int
    resolved_exact: int
    resolved_fuzzy: int
    unresolved: int
    outside_bd_bbox: int
    unresolved_reasons: dict[str, int] = field(default_factory=dict)
    per_type_resolved: dict[str, int] = field(default_factory=dict)

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


def resolve_locations_for_events(
    events_df: pd.DataFrame,
    gazetteer: Gazetteer,
) -> tuple[pd.DataFrame, LocationReport]:
    """For each event row, resolve its ``event['location_text']`` to a
    :class:`LocationMention`.

    Input expected: the verified-events parquet from notebook 08, with
    columns ``article_id, event_index, event_type, event(dict), …``.

    Output: same DataFrame, plus a ``location_mention`` column (dict or
    ``None``) and ``location_resolved`` bool.
    """
    required = {"article_id", "event_index", "event_type", "event"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(
            f"events_df missing required columns: {sorted(missing)}; "
            f"got {sorted(events_df.columns)}"
        )

    rows: list[dict[str, Any]] = []
    resolved_exact = 0
    resolved_fuzzy = 0
    unresolved = 0
    outside_bbox = 0
    with_text = 0
    unresolved_reasons: dict[str, int] = {}
    per_type_resolved: dict[str, int] = {}

    for src_row in events_df.itertuples(index=False):
        # Take a defensive copy of the event dict.
        ev = dict(src_row.event)
        loc_text = ev.get("location_text")
        out_row = {k: getattr(src_row, k) for k in events_df.columns}

        mention: LocationMention | None = None
        if loc_text:
            with_text += 1
            raw_loc = str(loc_text)

            # ── Foreign-location pre-filter ──────────────────────────────────
            # Skip the gazetteer entirely if the text names a foreign country
            # or region. This prevents Bangladesh place-name homonyms (e.g.
            # "Italy" union, "Uttar" village) from matching foreign strings.
            if _is_foreign_location(raw_loc):
                unresolved += 1
                unresolved_reasons["foreign_location"] = (
                    unresolved_reasons.get("foreign_location", 0) + 1
                )
                mention = LocationMention(
                    raw_text=raw_loc,
                    unresolved_reason="foreign_location",
                )
            else:
                # Translate Bengali-script place names before gazetteer lookup.
                resolved_text = normalize_bn_location(raw_loc)
                mention = gazetteer.resolve(resolved_text)

                # BD-bbox sanity check (Q6=a, Bangladesh-only).
                if mention.latitude is not None and mention.longitude is not None:
                    if not _within_bd_bbox(mention.latitude, mention.longitude):
                        outside_bbox += 1
                        mention = LocationMention(
                            raw_text=mention.raw_text,
                            unresolved_reason="outside_bd_bbox",
                        )

                if mention.geonames_id is not None:
                    if mention.match_score >= 0.999:
                        resolved_exact += 1
                    else:
                        resolved_fuzzy += 1
                    per_type_resolved[src_row.event_type] = (
                        per_type_resolved.get(src_row.event_type, 0) + 1
                    )
                else:
                    unresolved += 1
                    reason = mention.unresolved_reason or "unknown"
                    unresolved_reasons[reason] = unresolved_reasons.get(reason, 0) + 1

        out_row["location_mention"] = (
            mention.model_dump(mode="json") if mention is not None else None
        )
        out_row["location_resolved"] = bool(
            mention is not None and mention.geonames_id is not None
        )
        rows.append(out_row)

    out_df = pd.DataFrame(rows)
    report = LocationReport(
        input_events=len(events_df),
        events_with_location_text=with_text,
        resolved_exact=resolved_exact,
        resolved_fuzzy=resolved_fuzzy,
        unresolved=unresolved,
        outside_bd_bbox=outside_bbox,
        unresolved_reasons=unresolved_reasons,
        per_type_resolved=per_type_resolved,
    )
    logger.info(
        "resolve_locations: %d events, %d had location_text → %d exact + %d fuzzy resolved, "
        "%d unresolved (%d outside BD bbox)",
        len(events_df), with_text, resolved_exact, resolved_fuzzy, unresolved, outside_bbox,
    )
    return out_df, report


def write_located_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d located event rows to %s", len(df), out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _within_bd_bbox(lat: float, lon: float) -> bool:
    return (
        BD_BBOX["lat_min"] <= lat <= BD_BBOX["lat_max"]
        and BD_BBOX["lon_min"] <= lon <= BD_BBOX["lon_max"]
    )
