"""Surface normalizers for distilled-model event extraction.

Pure stdlib (+ an optional, lazily-loaded gazetteer). Turns raw entity
surfaces into canonical forms so downstream aggregation/KG lookups agree:

* ``canon_location`` — ``ঢাকা / ঢাকার / ঢাকায়`` → ``Dhaka`` (Bengali case forms
  collapse to one English name), while protecting real ``-র`` place names
  (``সাভার`` → ``Savar``, never ``সাভা``).
* ``canon_vehicle`` — ``ট্রাক / ট্রাকের / ট্রাকটি`` → ``ট্রাক`` (longest-prefix
  base-form match).
* date helpers — split the NER ``DATE`` class into real relative-date mentions
  vs times-of-day, and resolve the former against a publication date.

The gazetteer (``newsintel_staging.pipeline.location``) is imported **lazily**
so import order never matters: a driver can install ``rapidfuzz`` first, then
call :func:`reset_gazetteer` if it was probed too early. Everything degrades to
a no-op (locations stay raw, ``is_foreign`` always False) when it is absent.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta

# Trailing punctuation rides along on model spans ("floods." vs "floods",
# "ট্রাক," vs "ট্রাক") and splits one entity into several surface forms.
PUNCT = " \t\n।,.;:!?\"'“”‘’()[]{}—–-…"

_BN_CHAR = re.compile(r"[ঀ-৿]")
_BN_TRAIL = re.compile(r"[ঀ-৿]+$")


def norm(s: object) -> str:
    """NFC-normalise any value to a stable Unicode string."""
    return unicodedata.normalize("NFC", str(s))


# --------------------------------------------------------------------------- #
# Gazetteer (lazy, degrades gracefully)
# --------------------------------------------------------------------------- #

# None = not yet probed; else (bn_place_map, normalize_fn, foreign_fn, gaz_ok, foreign_ok)
_gaz_state: tuple | None = None


def _gaz() -> tuple:
    global _gaz_state
    if _gaz_state is None:
        bn_map, norm_fn, foreign_fn, gaz_ok, foreign_ok = {}, (lambda t: t), (lambda t: False), False, False
        try:
            from newsintel_staging.pipeline import location as _loc
            # Bind each helper independently: a stale location.py that predates
            # one function must disable only that feature, not all of them.
            if getattr(_loc, "_BN_PLACE_MAP", None) and getattr(_loc, "normalize_bn_location", None):
                bn_map, norm_fn, gaz_ok = _loc._BN_PLACE_MAP, _loc.normalize_bn_location, True
            if getattr(_loc, "_is_foreign_location", None):
                foreign_fn, foreign_ok = _loc._is_foreign_location, True
        except Exception:
            pass
        _gaz_state = (bn_map, norm_fn, foreign_fn, gaz_ok, foreign_ok)
    return _gaz_state


def reset_gazetteer() -> None:
    """Force the gazetteer to be re-probed on next use (call after installing
    ``rapidfuzz`` / syncing ``location.py``)."""
    global _gaz_state
    _gaz_state = None


def gazetteer_status() -> dict:
    """(gaz_ok, foreign_ok, n_place_names) — for a driver to report at startup."""
    bn_map, _, _, gaz_ok, foreign_ok = _gaz()
    return {"gazetteer": gaz_ok, "foreign_detection": foreign_ok, "place_names": len(bn_map)}


# --------------------------------------------------------------------------- #
# Locations
# --------------------------------------------------------------------------- #


def canon_location(text: object) -> str:
    """Bengali/English location surface → canonical English name (or raw)."""
    t = str(text).strip(" ,।-")
    bn_map, norm_fn, _, gaz_ok, _ = _gaz()
    if not t or not gaz_ok:
        return t
    if t in bn_map:                    # exact full match FIRST — protects সাভার→Savar
        return bn_map[t]
    if not _BN_CHAR.search(t):         # already English
        return t
    en = norm_fn(t)                    # ঢাকার → 'Dhakaর'
    en = _BN_TRAIL.sub("", en).strip()  # strip the leftover case suffix → 'Dhaka'
    return en if en and not _BN_CHAR.search(en) else t


def is_foreign_location(text: object) -> bool:
    """True if the (canonical) location names a non-Bangladesh place. Keys off
    country tokens, so it catches India/Pakistan/Myanmar but not foreign cities."""
    _, _, foreign_fn, _, _ = _gaz()
    return bool(foreign_fn(str(text)))


# --------------------------------------------------------------------------- #
# Vehicles
# --------------------------------------------------------------------------- #

# Same disease as locations: ট্রাক / ট্রাকের / ট্রাকটি are one truck in several
# case forms. Longest-prefix base-form match — safe here (unlike locations there
# is no সাভার-style vehicle word that legitimately ends in a case suffix).
VEHICLE_BASES: tuple[str, ...] = tuple(sorted([
    "মোটরসাইকেল", "মাইক্রোবাস", "প্রাইভেটকার", "অ্যাম্বুলেন্স", "কাভার্ডভ্যান",
    "অটোরিকশা", "বাইসাইকেল", "ট্রাক্টর", "সিএনজি", "পিকআপ", "রিকশা", "নসিমন",
    "ট্রলি", "টেম্পো", "লঞ্চ", "নৌকা", "ভ্যান", "সাইকেল", "বাইক", "লরি",
    "ট্রেন", "ট্রাক", "বাস", "কার",
    "motorcycle", "ambulance", "microbus", "rickshaw", "bicycle", "tractor",
    "pickup", "lorry", "train", "truck", "boat", "bus", "van", "car",
], key=len, reverse=True))


def canon_vehicle(text: object) -> str:
    t = str(text).strip(PUNCT)
    low = t.lower()
    for base in VEHICLE_BASES:
        if low.startswith(base.lower()):
            return base
    return t


def canon_entity(text: object, etype: str) -> str:
    """Canonicalise by entity type; other types just get punctuation trimmed."""
    if etype == "LOCATION":
        return canon_location(text)
    if etype == "VEHICLE":
        return canon_vehicle(text)
    return str(text).strip(PUNCT)


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #

BN_RELATIVE = {"গতকাল": -1, "আজ": 0, "আজকে": 0, "আগামীকাল": 1, "পরশু": -2}
BN_WEEKDAY = {"সোমবার": 0, "মঙ্গলবার": 1, "বুধবার": 2, "বৃহস্পতিবার": 3,
              "শুক্রবার": 4, "শনিবার": 5, "রোববার": 6, "রবিবার": 6}
BN_TIMEOFDAY = ("সকালে", "দুপুরে", "বিকেলে", "সন্ধ্যায়", "রাতে", "ভোরে", "রাত",
                "সকাল", "দুপুর", "বিকেল", "সন্ধ্যা")


def is_timeofday(mention: str) -> bool:
    m = str(mention).strip()
    return any(t == m or m.startswith(t) for t in BN_TIMEOFDAY)


def resolve_date(mention: str, pub: date | datetime | None) -> str | None:
    """Relative Bengali date mention + publication date → ISO date, else None."""
    if pub is None:
        return None
    if isinstance(pub, datetime):
        pub = pub.date()
    m = str(mention).strip()
    for k, delta in BN_RELATIVE.items():
        if k in m:
            return (pub + timedelta(days=delta)).isoformat()
    for k, wd in BN_WEEKDAY.items():
        if k in m:                     # most recent such weekday at/before pub
            return (pub - timedelta(days=(pub.weekday() - wd) % 7)).isoformat()
    return None


def parse_pub_dt(published_at: object) -> datetime | None:
    """Parse a publication timestamp (tz-naive) without pandas. Accepts ISO-ish
    strings like '2024-07-02 06:04:05+00:00' or '2024-07-02'."""
    if published_at is None:
        return None
    s = str(published_at).strip()
    if not s or s.lower() in ("nat", "nan", "none"):
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None)
    except (ValueError, TypeError):
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return None
