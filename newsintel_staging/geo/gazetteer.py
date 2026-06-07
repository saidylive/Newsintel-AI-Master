"""GeoNames Bangladesh gazetteer.

Loads ``newsintel_staging/geo/data/BD.txt`` (GeoNames country-dump format)
into an in-memory index and exposes :meth:`Gazetteer.resolve` for one
free-text location string.

Resolution strategy
-------------------

1. **Tokenize** the input text into candidate location names. Strip
   common noise (``"highway"``, ``"area"``, ``"upazila"``, …), split on
   commas / hyphens / prepositions (``in``, ``at``, ``near``, …).
2. For each candidate, look up exact normalized matches against the
   name + asciiname + alternate-names index.
3. Among exact-match candidates across all tokens, pick the highest
   priority by feature code (ADM1 > ADM2 > ADM3 > PPL > …).
4. If no exact match anywhere, fall back to a rapidfuzz fuzzy match
   against the full set of normalized names; accept only if score ≥
   ``fuzzy_min_score`` (default 88).
5. Return a populated :class:`~newsintel_staging.schemas.base.LocationMention`
   with admin1/admin2/admin3 names back-filled from the gazetteer's own
   ADM rows, lat/lon, and a 0–1 ``match_score``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz, process

from newsintel_staging.schemas.base import LocationMention

logger = logging.getLogger(__name__)


DEFAULT_BD_TXT_PATH: Path = Path(__file__).parent / "data" / "BD.txt"

#: Approximate bounding box for Bangladesh — used for sanity-checking
#: resolved lat/lon (notebook 09 asserts hits fall inside).
BD_BBOX: dict[str, float] = {"lat_min": 20.0, "lat_max": 27.0, "lon_min": 88.0, "lon_max": 93.0}


# Feature-code priority: lower number = higher priority when picking
# among ties (administrative divisions trump populated places).
_FCODE_PRIORITY: dict[str, int] = {
    "ADM1": 0, "ADM2": 1, "ADM3": 2, "ADM4": 3,
    "PPLA": 4, "PPLA2": 5, "PPLA3": 6, "PPLA4": 7,
    "PPL": 8, "PPLC": 4, "PPLX": 9,
}
_DEFAULT_PRIORITY: int = 99

# Words we strip from input before tokenizing — they aren't place names
# but commonly appear next to one ("Tangail's Ghatail upazila").
_STOPWORD_TOKENS: frozenset[str] = frozenset({
    "highway", "area", "upazila", "district", "district.", "division",
    "region", "city", "town", "village", "thana", "union",
    "of", "in", "at", "near", "the", "a", "an", "on",
    "from", "to", "with", "and", "or",
    "north", "south", "east", "west", "central",
    "old", "new",
    "road", "street", "lane", "ave", "avenue",
})

# Split on punctuation + prepositions. Compiled once.
_SPLIT_RE = re.compile(r"[\s,;:/\-&()'’‘]+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\sÀ-ɏ]+")


@dataclass(slots=True, frozen=True)
class GazetteerRecord:
    """One row from BD.txt, post-parse."""

    geonames_id: int
    name: str
    feature_class: str
    feature_code: str
    country_code: str
    admin1_code: str
    admin2_code: str
    admin3_code: str
    latitude: float
    longitude: float
    population: int


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #


def _normalize_token(text: str) -> str:
    """Lowercase, strip diacritics' non-word chars, collapse whitespace."""
    return _PUNCT_STRIP_RE.sub("", text).lower().strip()


class Gazetteer:
    """In-memory GeoNames Bangladesh index.

    Lookup is keyed by normalized name (and every alternate name). One
    canonical name can have multiple records (homonyms), in which case
    :meth:`resolve` picks by feature-code priority.
    """

    def __init__(self, records: list[GazetteerRecord]) -> None:
        self.records = records
        # Build admin code → name lookups using the ADM* rows themselves.
        self._adm1_name: dict[str, GazetteerRecord] = {
            r.admin1_code: r for r in records if r.feature_code == "ADM1"
        }
        self._adm2_name: dict[tuple[str, str], GazetteerRecord] = {
            (r.admin1_code, r.admin2_code): r
            for r in records if r.feature_code == "ADM2"
        }
        self._adm3_name: dict[tuple[str, str, str], GazetteerRecord] = {
            (r.admin1_code, r.admin2_code, r.admin3_code): r
            for r in records if r.feature_code == "ADM3"
        }

        # Build the name → records index. Each record contributes its
        # primary name plus every alternate-name token.
        self._index: dict[str, list[GazetteerRecord]] = {}
        # Flat list of every distinct normalized name — used by rapidfuzz.
        self._all_names: list[str] = []
        seen_names: set[str] = set()

        for rec, alts in self._iter_with_alts(records):
            for raw in (rec.name, *alts):
                norm = _normalize_token(raw)
                if not norm:
                    continue
                self._index.setdefault(norm, []).append(rec)
                if norm not in seen_names:
                    seen_names.add(norm)
                    self._all_names.append(norm)

    @staticmethod
    def _iter_with_alts(records: list[GazetteerRecord]) -> Iterable[tuple[GazetteerRecord, list[str]]]:
        # Re-read the file? No — alternate names aren't stored on GazetteerRecord
        # to keep memory tight. We pass them in alongside via load_*.
        # This method exists to keep the constructor signature symmetric;
        # the loader populates the index directly. See _load_records_with_alts.
        for r in records:
            yield r, []

    # ----------------------------------------------------------------- #
    # Lookup
    # ----------------------------------------------------------------- #

    def resolve(
        self,
        location_text: str,
        *,
        fuzzy_min_score: int = 88,
    ) -> LocationMention:
        """Return a :class:`LocationMention` for one free-text location."""
        raw = (location_text or "").strip()
        if not raw:
            return LocationMention(raw_text="", unresolved_reason="empty_input")

        candidates = self._candidate_tokens(raw)
        if not candidates:
            return LocationMention(raw_text=raw, unresolved_reason="no_candidate_tokens")

        # Pass 1: collect exact matches across all candidate tokens.
        exact_hits: list[GazetteerRecord] = []
        matched_candidates: list[str] = []
        for cand in candidates:
            hits = self._index.get(cand, ())
            if hits:
                exact_hits.extend(hits)
                matched_candidates.append(cand)

        if exact_hits:
            # ── Coverage guard ────────────────────────────────────────────
            # Reject a match when a single short token accounts for a tiny
            # fraction of a long multi-part location string. This catches
            # cases like "Hathras, Uttar Pradesh" where "Uttar" (a BD village)
            # matches but the string clearly describes a foreign location.
            #
            # Rule: if only 1 token matched, that token is ≤ 6 chars, AND
            # there are ≥ 4 distinct candidate tokens, reject as ambiguous.
            # (Threshold: ≤ 6 chars excludes specific place names like
            # "sylhet"(6) but would catch "uttar"(5), "italy"(5).)
            if (
                len(matched_candidates) == 1
                and len(matched_candidates[0]) <= 6
                and len(candidates) >= 4
            ):
                return LocationMention(
                    raw_text=raw,
                    unresolved_reason="low_match_coverage",
                )

            best = self._pick_best(exact_hits)
            return self._build_mention(raw, best, match_score=1.0)

        # Pass 2: fuzzy fallback on the longest candidate (likely the place name).
        longest = max(candidates, key=len)
        try:
            best_name, score, _ = process.extractOne(
                longest, self._all_names, scorer=fuzz.WRatio,
            ) or (None, 0, None)
        except Exception:
            best_name, score = None, 0
        if best_name and score >= fuzzy_min_score:
            recs = self._index.get(best_name, [])
            if recs:
                best = self._pick_best(recs)
                return self._build_mention(raw, best, match_score=score / 100.0)

        return LocationMention(raw_text=raw, unresolved_reason="no_match")

    # ----------------------------------------------------------------- #
    # Internals
    # ----------------------------------------------------------------- #

    @staticmethod
    def _candidate_tokens(text: str) -> list[str]:
        """Break free-text into normalized candidate place names.

        Returns a deduped list, longest-first (so the most-specific
        token gets first crack at fuzzy fallback).
        """
        parts = _SPLIT_RE.split(text)
        candidates: list[str] = []
        seen: set[str] = set()

        # Single tokens
        for p in parts:
            norm = _normalize_token(p)
            if not norm or len(norm) < 3 or norm in _STOPWORD_TOKENS:
                continue
            if norm not in seen:
                seen.add(norm)
                candidates.append(norm)

        # Bigrams (adjacent non-stopword tokens) — catches "Bara Bazar" etc.
        toks = [
            _normalize_token(p) for p in parts
            if _normalize_token(p) and _normalize_token(p) not in _STOPWORD_TOKENS
        ]
        for i in range(len(toks) - 1):
            bg = f"{toks[i]} {toks[i+1]}"
            if bg not in seen and len(bg) >= 5:
                seen.add(bg)
                candidates.append(bg)

        # Longest-first.
        return sorted(candidates, key=len, reverse=True)

    @staticmethod
    def _pick_best(records: list[GazetteerRecord]) -> GazetteerRecord:
        """Among multiple matches, prefer higher feature priority, then population."""
        return min(
            records,
            key=lambda r: (
                _FCODE_PRIORITY.get(r.feature_code, _DEFAULT_PRIORITY),
                -r.population,
            ),
        )

    def _build_mention(
        self,
        raw_text: str,
        rec: GazetteerRecord,
        *,
        match_score: float,
    ) -> LocationMention:
        """Hydrate the LocationMention with admin hierarchy."""
        division = self._adm1_name.get(rec.admin1_code)
        district = self._adm2_name.get((rec.admin1_code, rec.admin2_code))
        upazila = self._adm3_name.get((rec.admin1_code, rec.admin2_code, rec.admin3_code))
        return LocationMention(
            raw_text=raw_text,
            geonames_id=rec.geonames_id,
            matched_name=rec.name,
            feature_code=rec.feature_code,
            country=rec.country_code or None,
            division=division.name if division else None,
            district=district.name if district else None,
            upazila=upazila.name if upazila else None,
            latitude=rec.latitude,
            longitude=rec.longitude,
            match_score=match_score,
        )


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #


def load_gazetteer_from_path(path: Path) -> Gazetteer:
    """Parse a GeoNames country-dump TSV into a :class:`Gazetteer`."""
    if not path.is_file():
        raise FileNotFoundError(f"Gazetteer file not found: {path}")

    records: list[GazetteerRecord] = []
    record_alts: list[list[str]] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 19:
                continue
            try:
                rec = GazetteerRecord(
                    geonames_id=int(parts[0]),
                    name=parts[1],
                    feature_class=parts[6],
                    feature_code=parts[7],
                    country_code=parts[8],
                    admin1_code=parts[10],
                    admin2_code=parts[11],
                    admin3_code=parts[12],
                    latitude=float(parts[4]) if parts[4] else 0.0,
                    longitude=float(parts[5]) if parts[5] else 0.0,
                    population=int(parts[14]) if parts[14] else 0,
                )
            except (ValueError, IndexError):
                continue
            records.append(rec)
            # alternatenames are comma-separated; asciiname is in slot 2.
            alts: list[str] = []
            if parts[2]:
                alts.append(parts[2])
            if parts[3]:
                alts.extend(parts[3].split(","))
            record_alts.append(alts)

    # Build the gazetteer; we have to populate the index ourselves with alts.
    gz = Gazetteer.__new__(Gazetteer)
    gz.records = records
    gz._adm1_name = {r.admin1_code: r for r in records if r.feature_code == "ADM1"}
    gz._adm2_name = {(r.admin1_code, r.admin2_code): r for r in records if r.feature_code == "ADM2"}
    gz._adm3_name = {
        (r.admin1_code, r.admin2_code, r.admin3_code): r
        for r in records if r.feature_code == "ADM3"
    }
    gz._index = {}
    gz._all_names = []
    seen: set[str] = set()
    for rec, alts in zip(records, record_alts, strict=True):
        for raw in (rec.name, *alts):
            norm = _normalize_token(raw)
            if not norm:
                continue
            gz._index.setdefault(norm, []).append(rec)
            if norm not in seen:
                seen.add(norm)
                gz._all_names.append(norm)

    logger.info(
        "Loaded gazetteer: %d records, %d unique normalized names, %d ADM1, %d ADM2, %d ADM3",
        len(records), len(gz._all_names),
        len(gz._adm1_name), len(gz._adm2_name), len(gz._adm3_name),
    )
    return gz


@lru_cache(maxsize=1)
def load_default_bd_gazetteer() -> Gazetteer:
    """Cached loader for the bundled ``BD.txt``."""
    return load_gazetteer_from_path(DEFAULT_BD_TXT_PATH)
