"""Corrected end-to-end evaluator (v2) — event-level, normalization- and gazetteer-aware.

Scores predictions from ``pipelines/extraction_pipeline.py`` (one JSON per article,
fields ``event_type / locations / attributes / relations``) against LLM-teacher
Pass-2 **silver** events.  Silver is NOT human gold: every number is agreement with
the teacher.

The original evaluator (``ml/evaluation/evaluate_all.py``) is left untouched; its
arithmetic is re-implemented faithfully in :func:`legacy_scoring` so old and new
numbers can be produced on identical inputs.  :func:`diagnose` attributes the gap to
individual methodological fixes (see ``research_reports/preprint_v0.2/_agent_notes/e2e_diagnosis.md``).

    python -m ml.evaluation.e2e_v2 --predictions P.jsonl --silver S.jsonl|S.parquet|DIR --out OUT

Pure Python + pandas/numpy/scipy; no torch, no network, no LLM.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

GEO_PATH = Path(__file__).resolve().parents[2] / "newsintel_staging" / "geo" / "data" / "BD.txt"
SUPPORTED_TYPES = ("accident", "disaster", "crime")   # classifier label set (ml/models/event_classification/schema.py)
UNSUPPORTED_TYPES = ("crop_report",)                  # dropped from the classifier (<60 silver examples)

# --------------------------------------------------------------------------- #
# Value cleaning / normalization
# --------------------------------------------------------------------------- #

_BAD = {"", "none", "nan", "null", "nat"}
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BN_NUM_WORDS = {"শূন্য": 0, "এক": 1, "দুই": 2, "দুজন": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6, "সাত": 7,
                 "আট": 8, "নয়": 9, "দশ": 10, "এগারো": 11, "বারো": 12, "তেরো": 13, "চৌদ্দ": 14,
                 "পনেরো": 15, "ষোল": 16, "সতেরো": 17, "আঠারো": 18, "উনিশ": 19, "বিশ": 20, "ত্রিশ": 30,
                 "চল্লিশ": 40, "পঞ্চাশ": 50, "ষাট": 60, "সত্তর": 70, "আশি": 80, "নব্বই": 90}
_EN_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_EN_NUM_WORDS |= {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                  "a": 1, "an": 1, "dozen": 12}
_MULT = {"lakh": 1e5, "lac": 1e5, "lakhs": 1e5, "crore": 1e7, "thousand": 1e3, "hazar": 1e3, "million": 1e6,
         "hundred": 1e2, "লাখ": 1e5, "কোটি": 1e7, "হাজার": 1e3, "শত": 1e2, "শ": 1e2}
_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)")
_SPLIT_RE = re.compile(r"[\s,;/()\-–—:|।]+")   # NOT \w-based: Bengali vowel signs are \W in Python re

# unit → (canonical, multiplier to canonical base). Base: tonne / hectare.
_UNITS = {"ton": ("tonne", 1.0), "tons": ("tonne", 1.0), "tonne": ("tonne", 1.0), "tonnes": ("tonne", 1.0),
          "mt": ("tonne", 1.0), "টন": ("tonne", 1.0), "kg": ("tonne", 1e-3), "কেজি": ("tonne", 1e-3),
          "maund": ("tonne", 0.0373), "maunds": ("tonne", 0.0373), "মণ": ("tonne", 0.0373),
          "hectare": ("hectare", 1.0), "hectares": ("hectare", 1.0), "ha": ("hectare", 1.0),
          "হেক্টর": ("hectare", 1.0), "acre": ("hectare", 0.4047), "acres": ("hectare", 0.4047), "একর": ("hectare", 0.4047)}


def lnorm(s: Any) -> str:
    """Original evaluator's norm(): NFC + lower + strip only (kept for the legacy path)."""
    return unicodedata.normalize("NFC", str(s)).strip().lower()


def norm_text(s: Any) -> str:
    """NFC, Bengali→ASCII digits, drop zero-width chars, collapse whitespace/punct edges, lower."""
    t = unicodedata.normalize("NFC", str(s)).translate(_BN_DIGITS)
    t = t.replace("\u200c", "").replace("\u200d", "").replace("\u00a0", " ")
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t.strip(" .,;:।-–—\"'()[]")


def clean_values(v: Any) -> list[Any]:
    """Scalar/list/ndarray → list of non-empty python values (None/'nan'/'none' dropped)."""
    if v is None:
        return []
    if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
        v = v.tolist()
    items = v if isinstance(v, (list, tuple, set)) else [v]
    out = []
    for x in items:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            continue
        if isinstance(x, str) and x.strip().lower() in _BAD:
            continue
        out.append(x)
    return out


def parse_number(x: Any) -> float | None:
    """'৩', '3', '3.0', '1,200', 'তিন', 'five', '২ লাখ', '5 lakh' → float; None if no number."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return None if (isinstance(x, float) and np.isnan(x)) else float(x)
    t = norm_text(x)
    if not t:
        return None
    m = _NUM_RE.search(t)
    words = [w for w in _SPLIT_RE.split(t) if w]
    if m:
        val = float(m.group(1).replace(",", ""))
        after = t[m.end():].strip().split(" ")[0] if t[m.end():].strip() else ""
        return val * _MULT.get(after, 1.0)
    for i, w in enumerate(words):
        if w in _BN_NUM_WORDS or w in _EN_NUM_WORDS:
            val = float(_BN_NUM_WORDS.get(w, _EN_NUM_WORDS.get(w)))
            nxt = words[i + 1] if i + 1 < len(words) else ""
            return val * _MULT.get(nxt, 1.0)
    return None


def parse_quantity(x: Any) -> tuple[float | None, str | None]:
    """Value + canonical base unit ('5 lakh tonnes' → (500000, 'tonne'); '2 maund' → (0.0746,'tonne'))."""
    val = parse_number(x)
    if val is None or not isinstance(x, str):
        return val, None
    for w in (w for w in _SPLIT_RE.split(norm_text(x)) if w):
        if w in _UNITS:
            u, mult = _UNITS[w]
            return val * mult, u
    return val, None


# categorical vocab: surface (en/bn, suffix-stripped) → canonical English token
_VOCAB = {
    "crime": {"হত্যা": "murder", "খুন": "murder", "murder": "murder", "চুরি": "theft", "theft": "theft",
              "ডাকাতি": "robbery", "robbery": "robbery", "ধর্ষণ": "rape", "rape": "rape", "অপহরণ": "kidnapping",
              "kidnapping": "kidnapping", "গ্রেপ্তার": "arrest", "arrest": "arrest", "মাদক": "drug_bust",
              "drug": "drug_bust", "drug_bust": "drug_bust", "assault": "assault", "হামলা": "assault",
              "প্রতারণা": "other", "fraud": "other", "other": "other"},
    "disaster": {"বন্যা": "flood", "flood": "flood", "ঘূর্ণিঝড়": "cyclone", "cyclone": "cyclone",
                 "অগ্নিকাণ্ড": "fire", "fire": "fire", "ভূমিকম্প": "earthquake", "earthquake": "earthquake",
                 "ভূমিধস": "landslide", "landslide": "landslide", "খরা": "drought", "drought": "drought",
                 "storm": "storm", "ঝড়": "storm", "tsunami": "tsunami", "নদীভাঙন": "other", "other": "other"},
    "accident": {"road": "road", "rail": "rail", "industrial": "industrial", "marine": "marine", "air": "air",
                 "other": "other"},
    "vehicle": {"বাস": "bus", "bus": "bus", "ট্রাক": "truck", "truck": "truck", "lorry": "truck",
                "মোটরসাইকেল": "motorcycle", "motorcycle": "motorcycle", "motorbike": "motorcycle",
                "প্রাইভেটকার": "car", "car": "car", "private car": "car", "অটোরিকশা": "autorickshaw",
                "autorickshaw": "autorickshaw", "auto-rickshaw": "autorickshaw", "auto rickshaw": "autorickshaw",
                "সিএনজি": "cng", "cng": "cng", "ট্রেন": "train", "train": "train", "লঞ্চ": "launch",
                "launch": "launch", "microbus": "microbus", "মাইক্রোবাস": "microbus", "ambulance": "ambulance"},
    "crop": {"ধান": "rice", "rice": "rice", "paddy": "rice", "আমন": "aman", "aman": "aman", "বোরো": "boro",
             "boro": "boro", "আউশ": "aus", "aus": "aus", "পাট": "jute", "jute": "jute", "গম": "wheat",
             "wheat": "wheat", "আলু": "potato", "potato": "potato"},
}
_FIELD_VOCAB = {"crime_subtype": "crime", "disaster_subtype": "disaster", "accident_subtype": "accident",
                "vehicles_involved": "vehicle", "crop_name": "crop"}
_BN_SUFFIX = ("ের", "তে", "কে", "য়", "ে", "র")
_CROP_STOP = {"paddy", "crop", "crops", "season", "production"}


def _strip_bn_suffix(w: str) -> list[str]:
    out = [w]
    for suf in _BN_SUFFIX:
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            out.append(w[: -len(suf)])
    return out


def canon_terms(field: str, raw: Any) -> frozenset[str]:
    """Raw categorical string → set of canonical English tokens (unknown words kept as normalized text)."""
    vocab = _VOCAB.get(_FIELD_VOCAB.get(field, ""), {})
    t = norm_text(raw)
    if not t:
        return frozenset()
    if t in vocab:
        return frozenset({vocab[t]})
    out = set()
    for w in re.split(r"[\s/,_&]+", t):
        if not w:
            continue
        hit = next((vocab[c] for c in _strip_bn_suffix(w) if c in vocab), None)
        out.add(hit or w)
    if field == "crop_name":
        out -= _CROP_STOP
    return frozenset(out) or frozenset({t})


# --------------------------------------------------------------------------- #
# Gazetteer (bundled GeoNames BD.txt) — language/transliteration-aware matching
# --------------------------------------------------------------------------- #
# The repo's Gazetteer imports rapidfuzz and its _normalize_token uses ``\w`` which
# drops Bengali vowel signs (Mn/Mc marks); we parse BD.txt directly with a mark-safe key.

_BN_PLACE_MAP = {  # mirrors newsintel_staging/pipeline/location.py::_BN_PLACE_MAP (8 divisions, 64 districts, key areas)
    "ঢাকা": "Dhaka", "চট্টগ্রাম": "Chittagong", "রাজশাহী": "Rajshahi", "খুলনা": "Khulna", "বরিশাল": "Barisal",
    "সিলেট": "Sylhet", "রংপুর": "Rangpur", "ময়মনসিংহ": "Mymensingh", "গাজীপুর": "Gazipur",
    "নারায়ণগঞ্জ": "Narayanganj", "টাঙ্গাইল": "Tangail", "কিশোরগঞ্জ": "Kishoreganj", "নেত্রকোনা": "Netrokona",
    "জামালপুর": "Jamalpur", "শেরপুর": "Sherpur", "মানিকগঞ্জ": "Manikganj", "মুন্সিগঞ্জ": "Munshiganj",
    "নরসিংদী": "Narsingdi", "ফরিদপুর": "Faridpur", "গোপালগঞ্জ": "Gopalganj", "মাদারীপুর": "Madaripur",
    "রাজবাড়ী": "Rajbari", "শরীয়তপুর": "Shariatpur", "কুমিল্লা": "Comilla", "ব্রাহ্মণবাড়িয়া": "Brahmanbaria",
    "চাঁদপুর": "Chandpur", "লক্ষ্মীপুর": "Lakshmipur", "নোয়াখালী": "Noakhali", "ফেনী": "Feni",
    "কক্সবাজার": "Cox's Bazar", "রাঙ্গামাটি": "Rangamati", "খাগড়াছড়ি": "Khagrachhari", "বান্দরবান": "Bandarban",
    "চাঁপাইনবাবগঞ্জ": "Chapai Nawabganj", "নওগাঁ": "Naogaon", "নাটোর": "Natore", "পাবনা": "Pabna",
    "সিরাজগঞ্জ": "Sirajganj", "বগুড়া": "Bogra", "জয়পুরহাট": "Joypurhat", "কুড়িগ্রাম": "Kurigram",
    "গাইবান্ধা": "Gaibandha", "নীলফামারী": "Nilphamari", "দিনাজপুর": "Dinajpur", "ঠাকুরগাঁও": "Thakurgaon",
    "পঞ্চগড়": "Panchagarh", "লালমনিরহাট": "Lalmonirhat", "বাগেরহাট": "Bagerhat", "সাতক্ষীরা": "Satkhira",
    "যশোর": "Jessore", "নড়াইল": "Narail", "ঝিনাইদহ": "Jhenaidah", "মাগুরা": "Magura", "কুষ্টিয়া": "Kushtia",
    "মেহেরপুর": "Meherpur", "চুয়াডাঙ্গা": "Chuadanga", "পটুয়াখালী": "Patuakhali", "বরগুনা": "Barguna",
    "ভোলা": "Bhola", "ঝালকাঠি": "Jhalokati", "পিরোজপুর": "Pirojpur", "মৌলভীবাজার": "Moulvibazar",
    "হবিগঞ্জ": "Habiganj", "সুনামগঞ্জ": "Sunamganj", "সাভার": "Savar", "মিরপুর": "Mirpur", "উত্তরা": "Uttara",
    "গুলশান": "Gulshan", "মতিঝিল": "Motijheel", "কেরানীগঞ্জ": "Keraniganj", "আশুলিয়া": "Ashulia", "টঙ্গী": "Tongi",
}
_GEO_STOP = {"district", "zila", "jela", "upazila", "upazilla", "division", "thana", "city", "town", "area",
             "highway", "road", "union", "village", "sadar", "bangladesh", "জেলা", "উপজেলা", "বিভাগ", "মহাসড়ক",
             "এলাকা", "থানা", "সদর", "বাংলাদেশ", "of", "in", "at", "near", "the"}
_FC_RANK = {"ADM1": 0, "ADM2": 1, "ADM3": 2, "ADM4": 3, "PPLC": 4, "PPLA": 4, "PPLA2": 5, "PPLA3": 6, "PPL": 8}
_SKEL_DIGRAPHS = (("kh", "k"), ("gh", "g"), ("ch", "c"), ("sh", "s"), ("th", "t"), ("dh", "d"), ("ph", "f"),
                  ("bh", "b"), ("jh", "j"), ("ck", "k"), ("z", "j"), ("q", "k"), ("v", "b"), ("w", "b"))


def _geo_key(s: str) -> str:
    """Mark-safe lookup key: NFC lower, keep letters+marks+digits, drop everything else."""
    t = unicodedata.normalize("NFC", s).lower().translate(_BN_DIGITS)
    return "".join(c for c in t if unicodedata.category(c)[0] in "LMN")


def skeleton(s: str) -> str:
    """Transliteration-insensitive consonant skeleton (Barishal≈Barisal, Cumilla≈Comilla≈Kumilla)."""
    t = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if c.isascii() and c.isalpha())
    for a, b in _SKEL_DIGRAPHS:
        t = t.replace(a, b)
    t = re.sub(r"[aeiouyh]", "", t)
    return re.sub(r"(.)\1+", r"\1", t)


@dataclass(slots=True, frozen=True)
class GeoHit:
    """Resolved place. ``adm2`` empty ⇒ division-level only."""
    adm1: str
    adm2: str
    label: str      # English district (or division) name


class GeoIndex:
    """BD.txt → name-key index (incl. Bengali alternates) + ADM1/ADM2 skeleton index."""

    def __init__(self, path: Path = GEO_PATH) -> None:
        self.name_idx: dict[str, list[tuple[int, str, str, int]]] = defaultdict(list)  # key → (rank, adm1, adm2, pop)
        self.adm1_name: dict[str, str] = {}
        self.adm2_name: dict[tuple[str, str], str] = {}
        self.skel: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.available = path.is_file()
        if not self.available:
            return
        rows = []
        for line in path.open(encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) < 15:
                continue
            rows.append(p)
            if p[7] == "ADM1":
                self.adm1_name[p[10]] = p[1]
            elif p[7] == "ADM2":
                self.adm2_name[(p[10], p[11])] = p[1]
        for p in rows:
            fc, adm1, adm2 = p[7], p[10], p[11]
            rank = _FC_RANK.get(fc, 50)
            pop = int(p[14]) if p[14].isdigit() else 0
            names = [p[1], p[2], *p[3].split(",")]
            for nm in names:
                k = _geo_key(nm)
                if k:
                    self.name_idx[k].append((rank, adm1, adm2 if fc != "ADM1" else "", pop))
                if fc in ("ADM1", "ADM2") and nm and nm.isascii():
                    sk = skeleton(nm)
                    if len(sk) >= 3:
                        self.skel[sk].add((adm1, adm2 if fc == "ADM2" else ""))

    def _lookup(self, cand: str, allow_skel: bool) -> list[tuple[str, str]]:
        hits = self.name_idx.get(_geo_key(cand), [])
        if hits:
            adm2_hits = [h for h in hits if h[0] == 1]
            if adm2_hits:                                     # district name wins; also keep division reading
                out = {(h[1], h[2]) for h in adm2_hits}
                out |= {(h[1], "") for h in hits if h[0] == 0}
                return sorted(out)
            best = min(hits, key=lambda h: (h[0], -h[3]))
            return [(best[1], best[2])]
        if allow_skel and cand.isascii():
            sk = skeleton(cand)
            if len(sk) >= 3 and sk in self.skel:
                return sorted(self.skel[sk])
        return []

    def resolve(self, text: str) -> frozenset[GeoHit]:
        """Free-text location (Bengali/English, comma-separated, inflected) → set of resolved places."""
        if not self.available or not str(text).strip():
            return frozenset()
        out: set[GeoHit] = set()
        t = unicodedata.normalize("NFC", str(text))
        for seg in re.split(r"[,;/()\-–—:|]+|\s+বা\s+", t):
            seg = seg.strip()
            if not seg:
                continue
            words = [w for w in seg.split() if norm_text(w) not in _GEO_STOP]
            cands = [" ".join(words), seg] + words
            for ci, cand in enumerate(dict.fromkeys(c for c in cands if c)):
                variants = []
                for v in _strip_bn_suffix(cand):
                    variants += [_BN_PLACE_MAP.get(v, v)] if v in _BN_PLACE_MAP else [v]
                found = []
                for v in variants:
                    found = self._lookup(v, allow_skel=len(v) >= 4)
                    if found:
                        break
                if found:
                    for a1, a2 in found:
                        lab = self.adm2_name.get((a1, a2)) if a2 else self.adm1_name.get(a1)
                        out.add(GeoHit(a1, a2, lab or a1))
                    break
        return frozenset(out)


@lru_cache(maxsize=1)
def get_geo() -> GeoIndex:
    return GeoIndex()


@lru_cache(maxsize=200_000)
def resolve_cached(text: str) -> frozenset[GeoHit]:
    return get_geo().resolve(text)


def geo_match(a: frozenset[GeoHit], b: frozenset[GeoHit], level: str = "district") -> bool:
    """district: same (adm1, adm2) both non-empty; division: same adm1."""
    if level == "division":
        return bool({h.adm1 for h in a} & {h.adm1 for h in b})
    return bool({(h.adm1, h.adm2) for h in a if h.adm2} & {(h.adm1, h.adm2) for h in b if h.adm2})


# --------------------------------------------------------------------------- #
# Schemas: prediction attributes ↔ silver fields
# --------------------------------------------------------------------------- #

PRED_ATTR_TO_REF = {"deaths": "death_count", "injuries": "injury_count", "affected": "affected_count",
                    "crop": "crop_name", "production_amount": "yield_value", "crime_type": "crime_subtype",
                    "disaster_type": "disaster_subtype", "vehicles": "vehicles_involved",
                    # already-silver names (serving pipeline / future preds)
                    "death_count": "death_count", "injury_count": "injury_count", "affected_count": "affected_count",
                    "crop_name": "crop_name", "yield_value": "yield_value", "crime_subtype": "crime_subtype",
                    "disaster_subtype": "disaster_subtype", "vehicles_involved": "vehicles_involved"}
REF_ALIASES = {"deaths": "death_count", "injuries": "injury_count", "injured_count": "injury_count",
               "crop": "crop_name", "production_amount": "yield_value", "crime_type": "crime_subtype",
               "disaster_type": "disaster_subtype", "vehicles": "vehicles_involved"}
FIELD_KIND = {"death_count": "num", "injury_count": "num", "missing_count": "num", "affected_count": "num",
              "displaced_count": "num", "victim_count": "num", "suspect_count": "num", "arrested_count": "num",
              "area_hectares": "num", "yield_value": "yield", "crime_subtype": "cat", "disaster_subtype": "cat",
              "accident_subtype": "cat", "crop_name": "cat", "vehicles_involved": "cat", "weapons": "cat",
              "location": "loc"}
PREDICTABLE = {"death_count", "injury_count", "affected_count", "yield_value", "crime_subtype",
               "disaster_subtype", "crop_name", "vehicles_involved", "location"}
NON_PREDICTABLE_NOTE = {"missing_count", "displaced_count", "victim_count", "suspect_count", "arrested_count",
                        "area_hectares", "accident_subtype", "weapons", "event_date_text"}
# relation labels with a truly comparable silver field → (silver field, kind)
COMPARABLE_REL = {"OCCURRED_IN": "location", "INVOLVES_VEHICLE": "vehicles_involved", "HAS_CRIME_TYPE": "crime_subtype",
                  "HAS_DISASTER_TYPE": "disaster_subtype", "HAS_CROP": "crop_name",
                  "HAS_DEATH_COUNT": "death_count", "HAS_INJURY_COUNT": "injury_count",
                  "HAS_AFFECTED_COUNT": "affected_count"}
EXCLUDED_REL = {"OCCURRED_ON": "silver event_date_text is verbatim, un-normalised (no comparable date)",
                "HAS_PRODUCTION_AMOUNT": "unit-bearing quantity; tails lack units",
                "INVOLVES_PERSON": "silver has no person names (only victim/suspect COUNTS)",
                "INVOLVES_ORG": "silver has no organisation names",
                "HAS_DAMAGE_COUNT": "no silver counterpart (damage_amount_text is a currency string)",
                "ARRESTED_BY": "no silver counterpart"}
HEADLINE_FIELDS = sorted(PREDICTABLE - {"location"})   # for field_exact_match


# --------------------------------------------------------------------------- #
# Input loading
# --------------------------------------------------------------------------- #

def _sanitize(v: Any) -> Any:
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, dict):
        return {k: _sanitize(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_sanitize(x) for x in v]
    if isinstance(v, float) and not np.isnan(v) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except Exception:
            pass
    return v


def _flatten(rec: dict) -> dict:
    ev = rec.get("event")
    return {**rec, **ev} if isinstance(ev, dict) else rec


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_silver(path: str | Path) -> list[dict]:
    """.jsonl/.json, .parquet, or a directory of Pass-2 parquets (s05/s06/s07*, *pass2*; dryruns skipped)."""
    p = Path(path)
    files = sorted(p.glob("*.parquet")) if p.is_dir() else [p]
    rows: list[dict] = []
    for f in files:
        name = f.stem.lower()
        if p.is_dir() and ("dryrun" in name or not (name.startswith(("s05", "s06", "s07")) or "pass2" in name)):
            continue
        if f.suffix == ".parquet":
            df = pd.read_parquet(f)
            rows += [_flatten({k: _sanitize(v) for k, v in r.items()}) for r in df.to_dict("records")]
        elif f.suffix == ".jsonl":
            rows += [_flatten(_sanitize(r)) for r in load_jsonl(f)]
        elif f.suffix == ".json":
            obj = json.loads(f.read_text(encoding="utf-8"))
            rows += [_flatten(_sanitize(r)) for r in (obj if isinstance(obj, list) else [obj])]
    return rows


# --------------------------------------------------------------------------- #
# Legacy scoring — faithful re-implementation of ml/evaluation/evaluate_all.py
# --------------------------------------------------------------------------- #

def _legacy_merge(evs: list[dict]) -> dict:
    merged = {"article_id": evs[0].get("article_id"),
              "event_type": Counter(str(e.get("event_type", "")) for e in evs).most_common(1)[0][0],
              "evidence_spans": []}
    for e in evs:
        for k, v in e.items():
            if k in ("article_id", "event_type"):
                continue
            merged.setdefault(k, [])
            if isinstance(merged[k], list):
                merged[k].extend(v if isinstance(v, list) else [v])
    return merged


def _legacy_set_prf(pred_set: Iterable, gold_set: Iterable, partial: bool = False) -> tuple[float, float, float]:
    ps = {lnorm(x) for x in pred_set if str(x).strip()}
    gs = {lnorm(x) for x in gold_set if str(x).strip()}
    if partial:
        tp_p = sum(1 for p in ps if any(p in g or g in p for g in gs))
        tp_g = sum(1 for g in gs if any(p in g or g in p for p in ps))
    else:
        tp_p = tp_g = len(ps & gs)
    prec = tp_p / len(ps) if ps else (1.0 if not gs else 0.0)
    rec = tp_g / len(gs) if gs else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def _legacy_silver_values(ref: dict, keys: list[str]) -> list[str]:
    out = []
    for k in keys:
        v = ref.get(k)
        for x in (v if isinstance(v, list) else [v]):
            if x is None:
                continue
            s = str(x).strip()
            if s and s.lower() not in _BAD:
                out.append(s)
    return out


_LEGACY_ENTITY_KEYS = ["location", "locations", "district", "place", "location_text"]
_LEGACY_FIELD2REL = {
    "location": "OCCURRED_IN", "locations": "OCCURRED_IN", "district": "OCCURRED_IN", "location_text": "OCCURRED_IN",
    "date": "OCCURRED_ON", "event_date_text": "OCCURRED_ON", "vehicles": "INVOLVES_VEHICLE", "vehicle": "INVOLVES_VEHICLE",
    "vehicles_involved": "INVOLVES_VEHICLE", "deaths": "HAS_DEATH_COUNT", "death_count": "HAS_DEATH_COUNT",
    "injuries": "HAS_INJURY_COUNT", "injured_count": "HAS_INJURY_COUNT", "injury_count": "HAS_INJURY_COUNT",
    "affected_count": "HAS_AFFECTED_COUNT", "displaced_count": "HAS_AFFECTED_COUNT", "crop": "HAS_CROP",
    "crops": "HAS_CROP", "crop_name": "HAS_CROP", "production_amount": "HAS_PRODUCTION_AMOUNT",
    "yield_value": "HAS_PRODUCTION_AMOUNT", "crime_type": "HAS_CRIME_TYPE", "crime_subtype": "HAS_CRIME_TYPE",
    "disaster_type": "HAS_DISASTER_TYPE", "disaster_subtype": "HAS_DISASTER_TYPE", "persons": "INVOLVES_PERSON",
    "organizations": "INVOLVES_ORG"}
_LEGACY_FIELD_KEYS = {
    "deaths": ["deaths", "death_count"], "injuries": ["injuries", "injured_count", "injury_count"],
    "affected": ["affected_count", "displaced_count"], "crop": ["crop", "crop_name"],
    "production_amount": ["production_amount", "yield_value"], "crime_type": ["crime_type", "crime_subtype"],
    "disaster_type": ["disaster_type", "disaster_subtype"]}


def legacy_scoring(preds: list[dict], silver: list[dict]) -> dict:
    """Re-implements evaluate_all.py's arithmetic (article_id alignment only; no fuzzy fallback).

    Quirks kept on purpose: all silver events of an article merged into ONE reference
    (majority event_type, unioned fields); per-pair F1 macro-averaged; empty gold ⇒ recall 1.0;
    substring 'partial' match; raw NFC+lower+strip strings; any-gold-in-pred field hit.
    Returns the same keys as the original ``e2e_eval_summary.json`` (+ P/R and counts).
    """
    by_id: dict[str, list[dict]] = defaultdict(list)
    for ev in silver:
        if ev.get("article_id"):
            by_id[ev["article_id"]].append(ev)
    pairs = [(p, _legacy_merge(by_id[p["article_id"]])) for p in preds if p.get("article_id") and p["article_id"] in by_id]
    if not pairs:
        return {"aligned_pairs": 0, "event_type_accuracy": None, "entity_f1": {}, "relation_f1": None,
                "field_exact_match": None}
    acc = float(np.mean([lnorm(r.get("event_type", "")) == lnorm(p.get("event_type", "unknown")) for p, r in pairs]))
    ent: dict[str, list[tuple]] = {"exact": [], "partial": []}
    for p, r in pairs:
        gold = _legacy_silver_values(r, _LEGACY_ENTITY_KEYS)
        for mode in ent:
            ent[mode].append(_legacy_set_prf(p.get("locations", []), gold, partial=(mode == "partial")))
    rel = []
    for p, r in pairs:
        gold = {(rn, lnorm(v)) for f, rn in _LEGACY_FIELD2REL.items() for v in _legacy_silver_values(r, [f])}
        pr = {(x["relation"], lnorm(x["tail"])) for x in p.get("relations", [])}
        m = lambda a, b: a[0] == b[0] and (a[1] in b[1] or b[1] in a[1])  # noqa: E731
        tp_p = sum(1 for x in pr if any(m(x, g) for g in gold))
        tp_g = sum(1 for g in gold if any(m(x, g) for x in pr))
        prec = tp_p / len(pr) if pr else (1.0 if not gold else 0.0)
        rc = tp_g / len(gold) if gold else 1.0
        rel.append((prec, rc, 2 * prec * rc / (prec + rc) if prec + rc else 0.0))
    hits = []
    for p, r in pairs:
        attrs = p.get("attributes", {})
        for f, keys in _LEGACY_FIELD_KEYS.items():
            gold = _legacy_silver_values(r, keys)
            if not gold:
                continue
            got = attrs.get(f)
            got_l = [lnorm(x) for x in (got if isinstance(got, list) else [got])] if got is not None else []
            hits.append(any(lnorm(g) in got_l for g in gold))
    mean = lambda xs, i: float(np.mean([x[i] for x in xs]))  # noqa: E731
    return {"aligned_pairs": len(pairs), "event_type_accuracy": round(acc, 3),
            "entity_f1": {"locations_exact": round(mean(ent["exact"], 2), 3),
                          "locations_partial": round(mean(ent["partial"], 2), 3)},
            "entity_precision_recall": {m_: {"precision": round(mean(v, 0), 3), "recall": round(mean(v, 1), 3)}
                                        for m_, v in ent.items()},
            "relation_f1": round(mean(rel, 2), 3), "relation_precision_recall": [round(mean(rel, 0), 3), round(mean(rel, 1), 3)],
            "field_exact_match": round(float(np.mean(hits)), 3) if hits else None, "field_denominator": len(hits)}


# --------------------------------------------------------------------------- #
# v2 engine
# --------------------------------------------------------------------------- #

@dataclass(slots=True, frozen=True)
class ScoreConfig:
    normalize: bool = True        # digits/units/vocab/gazetteer normalization vs raw NFC+lower strings
    align: str = "event"          # "event" (Hungarian within article) | "merge" (legacy: 1 merged ref per article)
    relaxed: bool = True          # which variant feeds the headline numbers (both are always recorded)
    min_sim: float = 0.2          # alignment threshold (event mode)
    force_singleton: bool = True  # 1 pred × 1 ref in an article are always paired (type error stays visible)


@dataclass(slots=True, frozen=True)
class Ref:
    article_id: str
    event_type: str
    fields: dict
    text: str


@dataclass(slots=True, frozen=True)
class Pred:
    article_id: str
    event_type: str
    fields: dict
    rels: list
    text: str


def build_ref(ev: dict) -> Ref:
    f: dict[str, list] = {}
    for k, v in ev.items():
        name = REF_ALIASES.get(k, k)
        if name in FIELD_KIND or name in NON_PREDICTABLE_NOTE:
            f.setdefault(name, []).extend(clean_values(v))
    loc = clean_values(ev.get("location_text"))
    mention = ev.get("location_mention")
    if isinstance(mention, dict) and mention.get("district"):
        f["location_hint"] = [mention["district"]]
    if loc:
        f["location"] = loc
    ev_txt = " ".join([s.get("text", "") for s in ev.get("evidence_spans", []) or [] if isinstance(s, dict)]
                      + [str(ev.get("summary", "") or "")])
    return Ref(str(ev.get("article_id")), str(ev.get("event_type", "")), {k: v for k, v in f.items() if v}, ev_txt)


def build_pred(p: dict) -> Pred:
    f: dict[str, list] = {}
    for k, v in (p.get("attributes") or {}).items():
        if k in PRED_ATTR_TO_REF:
            f.setdefault(PRED_ATTR_TO_REF[k], []).extend(clean_values(v))
    locs = clean_values(p.get("locations"))
    if locs:
        f["location"] = locs
    rels = [(r.get("relation"), r.get("tail")) for r in p.get("relations", []) or [] if r.get("relation")]
    txt = " ".join(p.get("evidence_sentences", []) or []) + " " + str(p.get("summary", ""))
    return Pred(str(p.get("article_id")), str(p.get("event_type", "unknown")), f, rels, txt)


def merge_refs(refs: list[Ref]) -> Ref:
    f: dict[str, list] = defaultdict(list)
    for r in refs:
        for k, v in r.fields.items():
            f[k].extend(v)
    typ = Counter(r.event_type for r in refs).most_common(1)[0][0]
    return Ref(refs[0].article_id, typ, dict(f), " ".join(r.text for r in refs))


def _translit_place(v: str) -> str:
    """Bengali place tokens → English via the division/district map (suffix-tolerant), then norm_text."""
    out = []
    for w in re.split(r"(\s+|[,;/()\-–—:|]+)", unicodedata.normalize("NFC", v)):
        hit = next((_BN_PLACE_MAP[c] for c in _strip_bn_suffix(w.strip()) if c in _BN_PLACE_MAP), None)
        out.append(hit if hit else w)
    return norm_text("".join(out))


def _key(field: str, v: Any, norm_on: bool):
    """Prepared comparable form for one raw value."""
    kind = FIELD_KIND.get(field, "cat")
    if not norm_on:
        return ("raw", lnorm(v))
    if kind == "num":
        return ("num", parse_number(v), norm_text(v))
    if kind == "yield":
        q = parse_quantity(v)
        return ("num", q[0], norm_text(v))
    if kind == "loc":
        return ("loc", _translit_place(str(v)), resolve_cached(str(v)))
    return ("cat", canon_terms(field, v), norm_text(v))


def _match(field: str, a, b, relaxed: bool) -> bool:
    """a = prediction key, b = reference key."""
    if a[0] == "raw":
        return a[1] == b[1] or (relaxed and bool(a[1]) and bool(b[1]) and (a[1] in b[1] or b[1] in a[1]))
    if a[0] == "num":
        if a[1] is None or b[1] is None:
            return a[2] == b[2]
        if a[1] == b[1]:
            return True
        if not relaxed:
            return False
        tol = 0.1 * abs(b[1]) if field == "yield_value" else max(1.0, 0.1 * abs(b[1]))   # 10% (counts: ≥±1)
        return abs(a[1] - b[1]) <= tol
    if a[0] == "loc":
        if a[1] == b[1] and a[1]:
            return True
        return relaxed and geo_match(a[2], b[2]) if (a[2] and b[2]) else False
    if a[1] == b[1]:
        return True
    return relaxed and bool(a[1] & b[1])


def _greedy(preds: list, refs: list, field: str, relaxed: bool) -> int:
    """One-to-one greedy matching; returns #matched."""
    used, tp = set(), 0
    for r in refs:
        for i, p in enumerate(preds):
            if i not in used and _match(field, p, r, relaxed):
                used.add(i)
                tp += 1
                break
    return tp


def _dedupe(keys: list, field: str) -> list:
    """Collapse duplicates: same canonical form, or (loc) same resolved district."""
    out: list = []
    for k in keys:
        if any(_match(field, k, o, False) or (k[0] == "loc" and k[2] and o[2] and geo_match(k[2], o[2])) for o in out):
            continue
        out.append(k)
    return out


def _fields_of(pair_fields: dict, field: str, cfg: ScoreConfig, hint: bool = False) -> list:
    vals = pair_fields.get(field, [])
    keys = [_key(field, v, cfg.normalize) for v in vals]
    if hint and cfg.normalize and field == "location":
        for h in pair_fields.get("location_hint", []):
            keys.append(_key(field, h, True))
    return _dedupe(keys, field) if cfg.normalize else list(dict.fromkeys(keys))


def score_pair(pred: Pred | None, ref: Ref | None, cfg: ScoreConfig, ctr: Counter, errs: list | None = None,
               aid: str = "") -> None:
    """Accumulate field + relation counters for one aligned pair (either side may be None = unmatched)."""
    for field in sorted(PREDICTABLE):
        pk = _fields_of(pred.fields, field, cfg) if pred else []
        rk = _fields_of(ref.fields, field, cfg, hint=True) if ref else []
        for variant, relaxed in (("exact", False), ("relaxed", True)):
            tp = _greedy(pk, rk, field, relaxed)
            c = f"{variant}.field.{field}"
            ctr[c + ".tp"] += tp
            ctr[c + ".ref"] += len(rk)
            ctr[c + ".pred"] += len(pk)
            if errs is not None and variant == "relaxed" and (tp < len(rk) or tp < len(pk)):
                errs.append({"article_id": aid, "field": field, "kind": "unmatched_pair" if (pred is None or ref is None) else "mismatch",
                             "ref": " | ".join(map(str, (ref.fields.get(field, []) if ref else []))),
                             "pred": " | ".join(map(str, (pred.fields.get(field, []) if pred else []))),
                             "tp": tp, "n_ref": len(rk), "n_pred": len(pk)})
    # relations — only comparable labels
    ref_rel: dict[str, list] = defaultdict(list)
    if ref:
        for rel, field in COMPARABLE_REL.items():
            ref_rel[rel] = _fields_of(ref.fields, field, cfg, hint=True)
    pred_rel: dict[str, list] = defaultdict(list)
    if pred:
        for rel, tail in pred.rels:
            if rel in COMPARABLE_REL and tail is not None:
                pred_rel[rel].append(_key(COMPARABLE_REL[rel], tail, cfg.normalize))
            else:
                ctr[f"excluded_pred_rel.{rel}"] += 1
    for rel, field in COMPARABLE_REL.items():
        pk = _dedupe(pred_rel.get(rel, []), field) if cfg.normalize else list(dict.fromkeys(pred_rel.get(rel, [])))
        rk = ref_rel.get(rel, [])
        for variant, relaxed in (("exact", False), ("relaxed", True)):
            tp = _greedy(pk, rk, field, relaxed)
            c = f"{variant}.rel.{rel}"
            ctr[c + ".tp"] += tp
            ctr[c + ".ref"] += len(rk)
            ctr[c + ".pred"] += len(pk)
            if errs is not None and variant == "relaxed" and tp < len(pk):
                errs.append({"article_id": aid, "field": f"REL:{rel}", "kind": "spurious_relation",
                             "ref": " | ".join(map(str, (ref.fields.get(field, []) if ref else []))),
                             "pred": " | ".join(str(t[-1] if t[0] != "cat" else t[2]) for t in pk), "tp": tp,
                             "n_ref": len(rk), "n_pred": len(pk)})


def _sim(p: Pred, r: Ref) -> float:
    """Alignment similarity in [0,1] = 0.35·type_eq + 0.25·loc_match + 0.25·numeric_agree + 0.15·text_jaccard."""
    s = 0.35 * (p.event_type == r.event_type)
    pl, rl = p.fields.get("location", []), r.fields.get("location", [])
    if pl and rl:
        rk = [_key("location", v, True) for v in rl]
        s += 0.25 * any(_match("location", _key("location", v, True), k, True) for v in pl for k in rk)
    shared = [f for f in ("death_count", "injury_count", "affected_count") if p.fields.get(f) and r.fields.get(f)]
    if shared:
        ok = sum(1 for f in shared if any(parse_number(a) == parse_number(b) for a in p.fields[f] for b in r.fields[f]))
        s += 0.25 * ok / len(shared)
    ta, tb = set(norm_text(p.text).split()), set(norm_text(r.text).split())
    s += 0.15 * (len(ta & tb) / len(ta | tb) if ta | tb else 0.0)
    return s


def align_article(preds: list[Pred], refs: list[Ref], cfg: ScoreConfig) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Hungarian assignment on _sim; returns (pairs, unmatched_pred_idx, unmatched_ref_idx)."""
    if not preds or not refs:
        return [], list(range(len(preds))), list(range(len(refs)))
    if cfg.force_singleton and len(preds) == 1 and len(refs) == 1:
        return [(0, 0, _sim(preds[0], refs[0]))], [], []
    from scipy.optimize import linear_sum_assignment
    S = np.array([[_sim(p, r) for r in refs] for p in preds])
    ri, ci = linear_sum_assignment(-S)
    pairs = [(int(i), int(j), float(S[i, j])) for i, j in zip(ri, ci) if S[i, j] >= cfg.min_sim]
    mp, mr = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    return pairs, [i for i in range(len(preds)) if i not in mp], [j for j in range(len(refs)) if j not in mr]


def score_articles(preds: list[dict], silver: list[dict], cfg: ScoreConfig = ScoreConfig(),
                   collect_errors: bool = False) -> tuple[dict[str, Counter], dict]:
    """Per-article counters (for bootstrap) + side info (error rows, coverage, alignment stats)."""
    refs_by: dict[str, list[Ref]] = defaultdict(list)
    for ev in silver:
        if ev.get("article_id"):
            refs_by[str(ev["article_id"])].append(build_ref(ev))
    preds_by: dict[str, list[Pred]] = defaultdict(list)
    for p in preds:
        if p.get("article_id"):
            preds_by[str(p["article_id"])].append(build_pred(p))
    errs: list | None = [] if collect_errors else None
    per_article: dict[str, Counter] = {}
    info = {"n_pred_articles": len(preds_by), "n_ref_articles": len(refs_by),
            "n_pred_articles_without_silver": len(set(preds_by) - set(refs_by)),
            "n_silver_articles_without_pred": len(set(refs_by) - set(preds_by)), "type_rows": []}
    # articles scored: every silver article (missing prediction ⇒ FN) — but legacy skipped them; report both
    for aid in sorted(refs_by):
        ctr = Counter()
        refs, ps = refs_by[aid], preds_by.get(aid, [])
        for r in refs:                                   # reference coverage (independent of alignment)
            ctr["cov.events"] += 1
            ctr[f"cov.type.{r.event_type}"] += 1
            for f in r.fields:
                ctr[f"cov.{f}"] += 1
        if cfg.align == "merge":
            mref = merge_refs(refs)
            pairs = [(i, 0, 0.0) for i in range(len(ps))]
            un_p, un_r = [], ([0] if not ps else [])
            refs_eff = [mref]
        else:
            refs_eff = refs
            pairs, un_p, un_r = align_article(ps, refs, cfg)
        for i, j, s in pairs:
            p, r = ps[i], refs_eff[j]
            ctr["ev.matched"] += 1
            ctr[f"conf.{r.event_type}|{p.event_type}"] += 1
            score_pair(p, r, cfg, ctr, errs, aid)
            if collect_errors:
                info["type_rows"].append({"article_id": aid, "ref_type": r.event_type, "pred_type": p.event_type,
                                          "sim": round(s, 3), "correct": r.event_type == p.event_type})
        for i in un_p:
            ctr["ev.unmatched_pred"] += 1
            score_pair(ps[i], None, cfg, ctr, errs, aid)
        for j in un_r:
            ctr["ev.unmatched_ref"] += 1
            ctr[f"unmatched_ref_type.{refs_eff[j].event_type}"] += 1
            score_pair(None, refs_eff[j], cfg, ctr, errs, aid)
        ctr["ev.pred"] += len(ps)
        ctr["ev.ref"] += len(refs_eff)
        per_article[aid] = ctr
    info["errors"] = errs or []
    return per_article, info


def _sum(counters: Iterable[Counter]) -> Counter:
    tot: Counter = Counter()
    for c in counters:
        tot.update(c)
    return tot


def _prf(tp_r: float, n_ref: float, tp_p: float, n_pred: float) -> dict:
    r = tp_r / n_ref if n_ref else float("nan")
    p = tp_p / n_pred if n_pred else float("nan")
    f = 2 * p * r / (p + r) if (p + r) and not np.isnan(p + r) else (0.0 if n_ref and n_pred else float("nan"))
    return {"precision": p, "recall": r, "f1": f, "tp": tp_r, "n_ref": n_ref, "n_pred": n_pred}


def type_metrics(tot: Counter) -> dict:
    conf = {tuple(k[5:].split("|", 1)): v for k, v in tot.items() if k.startswith("conf.")}
    labels = list(SUPPORTED_TYPES)
    per_class = {}
    for c in labels:
        tp = conf.get((c, c), 0)
        n_ref = sum(v for (r, _), v in conf.items() if r == c)
        pred_sup = sum(v for (r, p), v in conf.items() if p == c and r in SUPPORTED_TYPES)
        pred_all = sum(v for (_, p), v in conf.items() if p == c)
        per_class[c] = {"support": n_ref, "recall": tp / n_ref if n_ref else float("nan"),
                        "precision_excl_crop_refs": tp / pred_sup if pred_sup else float("nan"),
                        "precision_incl_crop_refs": tp / pred_all if pred_all else float("nan")}
        pe = per_class[c]["precision_excl_crop_refs"]; re_ = per_class[c]["recall"]
        per_class[c]["f1_excl_crop_refs"] = 2 * pe * re_ / (pe + re_) if pe == pe and re_ == re_ and (pe + re_) else float("nan")
    sup = sum(v for (r, _), v in conf.items() if r in SUPPORTED_TYPES)
    sup_ok = sum(v for (r, p), v in conf.items() if r == p and r in SUPPORTED_TYPES)
    allm = sum(conf.values())
    crop = {r: {"aligned": sum(v for (rr, _), v in conf.items() if rr == r),
                "predicted_as": {p: v for (rr, p), v in conf.items() if rr == r},
                "unmatched": tot.get(f"unmatched_ref_type.{r}", 0), "total_refs": tot.get(f"cov.type.{r}", 0)}
            for r in UNSUPPORTED_TYPES}
    return {"accuracy_supported_classes": sup_ok / sup if sup else float("nan"), "n_supported_aligned": sup,
            "accuracy_all_aligned_incl_unsupported": sum(v for (r, p), v in conf.items() if r == p) / allm if allm else float("nan"),
            "n_aligned": allm, "per_class": per_class, "unsupported_types": crop,
            "confusion": {f"{r}->{p}": v for (r, p), v in sorted(conf.items())}}


def summarize(tot: Counter, relaxed: bool = True) -> dict:
    """Full metric summary from summed counters (both exact and relaxed variants)."""
    out: dict[str, Any] = {"event_alignment": {k: tot.get(f"ev.{k}", 0) for k in ("matched", "pred", "ref", "unmatched_pred", "unmatched_ref")},
                           "event_type": type_metrics(tot), "fields": {}, "relations": {}}
    ev = out["event_alignment"]
    out["event_alignment"] |= {"event_precision": ev["matched"] / ev["pred"] if ev["pred"] else float("nan"),
                               "event_recall": ev["matched"] / ev["ref"] if ev["ref"] else float("nan")}
    for variant in ("exact", "relaxed"):
        fd, rl = {}, {}
        for f in sorted(PREDICTABLE):
            c = f"{variant}.field.{f}"
            fd[f] = _prf(tot[c + ".tp"], tot[c + ".ref"], tot[c + ".tp"], tot[c + ".pred"]) | {"coverage_refs_with_field": tot.get(f"cov.{f}", 0)}
        for rel in COMPARABLE_REL:
            c = f"{variant}.rel.{rel}"
            rl[rel] = _prf(tot[c + ".tp"], tot[c + ".ref"], tot[c + ".tp"], tot[c + ".pred"])
        hf = [fd[f] for f in HEADLINE_FIELDS]
        n_ref, tp = sum(x["n_ref"] for x in hf), sum(x["tp"] for x in hf)
        micro_rel = _prf(sum(x["tp"] for x in rl.values()), sum(x["n_ref"] for x in rl.values()),
                         sum(x["tp"] for x in rl.values()), sum(x["n_pred"] for x in rl.values()))
        macro = lambda d, k: float(np.nanmean([x[k] for x in d.values() if x["n_ref"]])) if any(x["n_ref"] for x in d.values()) else float("nan")  # noqa: E731
        out["fields"][variant] = {"per_field": fd, "micro_accuracy_on_refs": tp / n_ref if n_ref else float("nan"),
                                  "micro_n_ref": n_ref, "macro_recall": macro({f: fd[f] for f in HEADLINE_FIELDS}, "recall"),
                                  "location": fd["location"]}
        out["relations"][variant] = {"per_relation": rl, "micro": micro_rel, "macro_f1": macro(rl, "f1")}
    v = "relaxed" if relaxed else "exact"
    out["headline"] = {"variant": v, "event_type_accuracy": out["event_type"]["accuracy_supported_classes"],
                       "field_exact_match": out["fields"][v]["micro_accuracy_on_refs"],
                       "relation_f1": out["relations"][v]["micro"]["f1"], "location_f1": out["fields"][v]["location"]["f1"]}
    out["relation_scope"] = {"scored": sorted(COMPARABLE_REL), "excluded": EXCLUDED_REL,
                             "excluded_pred_relations": {k.split(".", 1)[1]: v for k, v in tot.items() if k.startswith("excluded_pred_rel.")}}
    out["fields_not_scored"] = sorted(NON_PREDICTABLE_NOTE)
    return out


def bootstrap_ci(per_article: dict[str, Counter], cfg: ScoreConfig, n: int = 200, seed: int = 13, alpha: float = 0.05) -> dict:
    """Seeded percentile bootstrap over ARTICLES of the four headline metrics."""
    ids = list(per_article)
    if not ids:
        return {}
    rng = np.random.default_rng(seed)
    cs = [per_article[i] for i in ids]
    draws = {k: [] for k in ("event_type_accuracy", "field_exact_match", "relation_f1", "location_f1")}
    for _ in range(n):
        idx = rng.integers(0, len(cs), len(cs))
        h = summarize(_sum(cs[i] for i in idx), cfg.relaxed)["headline"]
        for k in draws:
            draws[k].append(h[k])
    out = {}
    for k, v in draws.items():
        a = np.array(v, dtype=float)
        a = a[~np.isnan(a)]
        out[k] = {"lo": float(np.quantile(a, alpha / 2)), "hi": float(np.quantile(a, 1 - alpha / 2)), "n_boot": int(len(a))} if len(a) else None
    return out


def evaluate(preds: list[dict], silver: list[dict], cfg: ScoreConfig = ScoreConfig(), n_boot: int = 200,
             seed: int = 13, collect_errors: bool = True) -> dict:
    per_article, info = score_articles(preds, silver, cfg, collect_errors)
    tot = _sum(per_article.values())
    res = summarize(tot, cfg.relaxed)
    res["config"] = asdict(cfg)
    res["coverage"] = {k: v for k, v in sorted(tot.items()) if k.startswith("cov.")}
    res["input"] = {k: v for k, v in info.items() if k not in ("errors", "type_rows")}
    res["bootstrap_95ci"] = bootstrap_ci(per_article, cfg, n_boot, seed) if n_boot else {}
    res["_errors"], res["_type_rows"] = info["errors"], info["type_rows"]
    res["gazetteer_available"] = get_geo().available
    return res


# --------------------------------------------------------------------------- #
# Diagnostic mode — attribute the gap to individual methodology fixes
# --------------------------------------------------------------------------- #

_HEAD = ("event_type_accuracy", "field_exact_match", "relation_f1", "location_f1")


def _legacy_row(preds, silver) -> dict:
    lg = legacy_scoring(preds, silver)
    return {"event_type_accuracy": lg["event_type_accuracy"], "field_exact_match": lg["field_exact_match"],
            "relation_f1": lg["relation_f1"], "location_f1": lg["entity_f1"].get("locations_exact")}


def diagnose(preds: list[dict], silver: list[dict]) -> pd.DataFrame:
    """Cumulative + leave-one-out ablations. Rows = configs; cols = 4 headline metrics (+ deltas).

    Steps: legacy → engine with legacy semantics (denominator/aggregation conventions only) →
    +normalization → +event-level alignment → +relaxed matching (= full v2).
    ``loo_*`` rows turn ONE fix off from the full v2 configuration.
    """
    rows = [{"config": "0_legacy (original evaluator)", **_legacy_row(preds, silver)}]
    steps = [("1_engine_conventions (raw strings, merged ref, exact)", ScoreConfig(False, "merge", False)),
             ("2_+normalization (digits/units/vocab/gazetteer)", ScoreConfig(True, "merge", False)),
             ("3_+event_level_alignment", ScoreConfig(True, "event", False)),
             ("4_+relaxed_matching (= full v2, relaxed)", ScoreConfig(True, "event", True)),
             ("loo_full_minus_normalization", ScoreConfig(False, "event", True)),
             ("loo_full_minus_event_alignment", ScoreConfig(True, "merge", True)),
             ("loo_full_minus_relaxed", ScoreConfig(True, "event", False))]
    for name, cfg in steps:
        pa, _ = score_articles(preds, silver, cfg)
        h = summarize(_sum(pa.values()), cfg.relaxed)["headline"]
        rows.append({"config": name, **{k: h[k] for k in _HEAD}})
    df = pd.DataFrame(rows)
    for m in _HEAD:
        df[f"d_{m}"] = df[m].astype(float).diff().where(df.config.str[0].isin(list("1234")), np.nan)
    return df


# --------------------------------------------------------------------------- #
# Output writers + CLI
# --------------------------------------------------------------------------- #

def _flat_metrics(res: dict) -> pd.DataFrame:
    rows = []
    for v in ("exact", "relaxed"):
        for f, m in res["fields"][v]["per_field"].items():
            rows.append({"scope": "field", "variant": v, "name": f, **m})
        for r, m in res["relations"][v]["per_relation"].items():
            rows.append({"scope": "relation", "variant": v, "name": r, **m})
        rows.append({"scope": "relation", "variant": v, "name": "MICRO", **res["relations"][v]["micro"]})
    return pd.DataFrame(rows)


def write_outputs(res: dict, diag: pd.DataFrame | None, legacy: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    errs, trows = res.pop("_errors"), res.pop("_type_rows")
    summary = {"legacy": legacy, "v2": res,
               "note": "Silver = LLM-teacher Pass-2 labels, not human gold. Scores are agreement with the teacher."}
    (out / "e2e_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    _flat_metrics(res).to_csv(out / "per_field_relation_metrics.csv", index=False)
    pd.DataFrame(errs).to_csv(out / "errors_fields_relations.csv", index=False)
    pd.DataFrame(trows).to_csv(out / "errors_event_type.csv", index=False)
    pd.DataFrame([{"ref": k.split("->")[0], "pred": k.split("->")[1], "count": v} for k, v in res["event_type"]["confusion"].items()]
                 ).to_csv(out / "type_confusion.csv", index=False)
    pd.DataFrame(res["event_type"]["per_class"]).T.rename_axis("class").reset_index().to_csv(out / "type_per_class.csv", index=False)
    if diag is not None:
        diag.to_csv(out / "diagnostic_ablation.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="sample_extracted_events.jsonl")
    ap.add_argument("--silver", required=True, help="Pass-2 silver: .jsonl/.json/.parquet or directory of parquets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-diagnose", action="store_true")
    a = ap.parse_args(argv)
    preds, silver = load_jsonl(a.predictions), load_silver(a.silver)
    print(f"{len(preds):,} predictions, {len(silver):,} silver events")
    legacy = legacy_scoring(preds, silver)
    res = evaluate(preds, silver, ScoreConfig(), a.bootstrap, a.seed)
    diag = None if a.no_diagnose else diagnose(preds, silver)
    write_outputs(res, diag, legacy, Path(a.out))
    print(json.dumps({"legacy": {k: legacy.get(k) for k in ("aligned_pairs", "event_type_accuracy", "field_exact_match", "relation_f1")} |
                      {"location_f1_exact": legacy.get("entity_f1", {}).get("locations_exact")},
                      "v2_headline": res["headline"], "ci95": res["bootstrap_95ci"]}, indent=2, default=float))
    if diag is not None:
        print(diag.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
