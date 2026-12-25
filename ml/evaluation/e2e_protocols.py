"""Four named end-to-end evaluation protocols with ONE shared result schema (v0.3 validation).

Imports (never edits) :mod:`ml.evaluation.e2e_v2` for loaders, gazetteer data and the legacy arithmetic.
The audit of e2e_v2 lives in ``research_reports/preprint_v0.3/13_EVALUATOR_ABLATION_REPORT.md``.

Protocols (silver = LLM teacher, NOT human gold; every score is agreement with the teacher):

* ``P0_original``            legacy arithmetic of ``evaluate_all.py`` (via ``e2e_v2.legacy_scoring``), raw strings.
* ``P1_strict_normalized``   article-level merged reference (legacy conventions) + normalization
                             (unicode, digits/units, cross-language vocabulary, gazetteer keys); exact equality, no tolerance.
* ``P2_event_aligned_strict`` event-level one-to-one (Hungarian) alignment with a *blind* similarity (no scored
                             values) + the same strict matching; no numeric tolerance, no relaxed geo.
* ``P3_relaxed``             P2 + documented relaxed rules, each with an id and individually switchable:
                             R_NUM_REL10, R_CAT_SUBSET, R_GEO_DISTRICT, R_GEO_SKEL (default on) and the
                             e2e_v2-compatible, defect-bearing R_NUM_V2TOL, R_CAT_OVERLAP_V2, R_GEO_AMBIG,
                             R_GEO_V2LEGACY (default off; ``V2_COMPAT`` preset switches them on).

Matching is two-pass: strict one-to-one first, then each relaxed rule (in priority order) on the leftovers, so
every relaxed-only acceptance is attributable to exactly one rule id.

    python -m ml.evaluation.e2e_protocols --predictions P.jsonl --silver DIR --out OUT [--bootstrap 1000 --seed 13]

Pure Python + numpy/pandas/scipy. No network.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ml.evaluation import e2e_v2 as V2

SUPPORTED = V2.SUPPORTED_TYPES
HEADLINE_FIELDS = tuple(V2.HEADLINE_FIELDS)
ALL_FIELDS = tuple(sorted(V2.PREDICTABLE))
COUNT_FIELDS = ("death_count", "injury_count", "affected_count")
COMPARABLE_REL = dict(V2.COMPARABLE_REL)
EXCLUDED_REL = dict(V2.EXCLUDED_REL)
TYPES_ALL = ("accident", "disaster", "crime", "crop_report", "unknown")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

RULES_CORRECTED = ("R_NUM_REL10", "R_CAT_SUBSET", "R_GEO_DISTRICT", "R_GEO_SKEL")
RULES_V2_ONLY = ("R_NUM_V2TOL", "R_CAT_OVERLAP_V2", "R_GEO_AMBIG", "R_GEO_V2LEGACY")
RULE_KIND = {"R_NUM_REL10": "num", "R_NUM_V2TOL": "num", "R_CAT_SUBSET": "cat", "R_CAT_OVERLAP_V2": "cat",
             "R_GEO_DISTRICT": "loc", "R_GEO_SKEL": "loc", "R_GEO_AMBIG": "loc", "R_GEO_V2LEGACY": "loc"}
RULE_ORDER = ("R_NUM_REL10", "R_NUM_V2TOL", "R_CAT_SUBSET", "R_CAT_OVERLAP_V2", "R_GEO_DISTRICT", "R_GEO_SKEL",
              "R_GEO_AMBIG", "R_GEO_V2LEGACY")
RULE_DOC = {
    "R_NUM_REL10": "numeric: |a-b| <= 10% of reference AND reference >= num_tol_min_ref (counts < 20 need exact equality); yield: 10%",
    "R_NUM_V2TOL": "e2e_v2 behaviour: counts tolerate max(1, 10%) so 9~10, 0~1, 1~2 are accepted (DEFECT)",
    "R_CAT_SUBSET": "categorical: canonical token set of one value is a proper subset of the other's (hypernym, e.g. rice ~ boro rice); stop-tokens and 'other' ignored",
    "R_CAT_OVERLAP_V2": "e2e_v2 behaviour: ANY shared token incl. stop words (DEFECT: boro rice ~ aman rice via 'rice')",
    "R_GEO_DISTRICT": "location: both resolve unambiguously to places in the same district (upazila ~ district: coarser granularity, by design)",
    "R_GEO_SKEL": "location: transliteration skeleton equal AND skeleton maps to exactly one admin unit (Barishal ~ Barisal)",
    "R_GEO_AMBIG": "e2e_v2 behaviour: ambiguous names accepted when ANY candidate district overlaps (DEFECT)",
    "R_GEO_V2LEGACY": "e2e_v2 resolver (single-word fallback, popularity pick, multi-candidate skeleton) -- anything only v2 accepts (DEFECT)"}


@dataclass(frozen=True)
class ProtoConfig:
    name: str
    align: str = "article"                 # "article" (merged ref) | "event" (Hungarian)
    align_features: str = "blind"          # blind | v2   (v2 = e2e_v2._sim, uses scored values -> optimistic)
    unicode: bool = True                   # NFC + ZWJ/ZWNJ removal + punctuation/whitespace edges
    digits_units: bool = True              # Bangla/Arabic digits, number words, lakh/crore, units, strict single number
    xlang: bool = True                     # bn<->en vocabulary, place map, bn suffixes, en plurals
    gazetteer: bool = True                 # entity keys from the bundled GeoNames BD.txt
    rules: tuple[str, ...] = ()            # relaxed rules enabled
    num_tol_rel: float = 0.1
    num_tol_min_ref: float = 20.0          # counts below this need exact equality under R_NUM_REL10
    v2_numeric_parse: bool = False         # first-number-wins parsing like e2e_v2.parse_number (age/multi-number defect)
    geo_dedupe: bool = False               # e2e_v2 collapses same-district predicted locations even in exact mode
    note: str = ""


P0 = ProtoConfig("P0_original", note="legacy arithmetic; raw strings")
P1 = ProtoConfig("P1_strict_normalized", align="article")
P2 = ProtoConfig("P2_event_aligned_strict", align="event")
P3 = ProtoConfig("P3_relaxed", align="event", rules=RULES_CORRECTED)
V2_COMPAT = ProtoConfig("P3_v2_compat", align="event", align_features="v2", rules=RULE_ORDER, num_tol_min_ref=0.0,
                        v2_numeric_parse=True, geo_dedupe=True,
                        note="e2e_v2 relaxed behaviours re-enabled through flags (comparison only; engine is not e2e_v2)")
PROTOCOLS = {c.name: c for c in (P0, P1, P2, P3)}

# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #

_ZW = dict.fromkeys(map(ord, "\u200c\u200d\u200b\u2060\ufeff"), None)
_EDGE = " .,;:।-–—\"'“”‘’()[]"
_STOPTOK = {"of", "the", "and", "in", "a", "an", "for", "with", "to", "at", "on", "by", "from", "or", "is", "was",
            "other", "others", "etc"}
_AGE_OR_NONCOUNT = re.compile(r"(year|বছর|বয়স|month|মাস|day|দিন|hour|ঘণ্টা|ঘন্টা|minute|মিনিট|tk|taka|টাকা|৳|\$|%|percent|শতাংশ|"
                              r"acre|hectare|একর|হেক্টর|km|কিমি|kg|কেজি|ton|টন|maund|মণ)", re.I)
_NUMTOK = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")
_COUNT_UNITS_OK = {"", "জন", "জনের", "people", "person", "persons", "killed", "dead", "deaths", "death", "injured",
                   "others", "more", "টি", "টা", "জনকে", "জনই", "প্রাণ", "lives"}
_PLACE_STOP = set(V2._GEO_STOP)
_DIV_WORDS = {"division", "বিভাগ"}


def digits_ascii(t: str) -> str:
    return "".join(str(unicodedata.decimal(c)) if unicodedata.category(c) == "Nd" else c for c in t)


def n_text(s: Any, unicode_on: bool) -> str:
    t = str(s)
    if not unicode_on:
        return t.strip().lower()
    t = unicodedata.normalize("NFC", t).translate(_ZW).replace("\u00a0", " ")
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t.strip(_EDGE)


def _tok(s: str) -> list[str]:
    return [w.strip(_EDGE) for w in re.split(r"\s+", s) if w.strip(_EDGE)]


def parse_number_strict(x: Any, cfg: ProtoConfig, count_like: bool = True) -> float | None:
    """Value or None. Bool/NaN -> None; digits (any script) / number words / multipliers; strings that contain
    several different numbers, or an age/currency/measure suffix (count fields), are NOT numbers (None)."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return None if (isinstance(x, (float, np.floating)) and np.isnan(x)) else float(x)
    if not cfg.digits_units:
        try:
            return float(str(x).strip())
        except ValueError:
            return None
    if cfg.v2_numeric_parse:
        return V2.parse_number(x)
    t = n_text(digits_ascii(str(x)), cfg.unicode)
    if not t:
        return None
    nums = _NUMTOK.findall(t)
    toks = _tok(t)
    if nums:
        if len({n.replace(",", "") for n in nums}) > 1:
            return None
        m = _NUMTOK.search(t)
        val = float(m.group(0).replace(",", ""))
        rest = t[m.end():].strip()
        nxt = _tok(rest)
        mult = 1.0
        if nxt and nxt[0] in V2._MULT:
            mult, nxt = V2._MULT[nxt[0]], nxt[1:]
        if count_like and (_AGE_OR_NONCOUNT.search(rest) or [w for w in nxt if w not in _COUNT_UNITS_OK] and len(nxt) > 3):
            return None
        return val * mult
    vals = []
    for i, w in enumerate(toks):
        if w in V2._BN_NUM_WORDS or (w in V2._EN_NUM_WORDS and w not in ("a", "an")):
            vals.append((i, float(V2._BN_NUM_WORDS.get(w, V2._EN_NUM_WORDS.get(w)))))
    if not vals:
        return None
    if len(vals) == 2 and vals[1][0] == vals[0][0] + 1 and vals[0][1] >= 20 and vals[0][1] % 10 == 0 and vals[1][1] < 10:
        base, nxt = vals[0][1] + vals[1][1], toks[vals[1][0] + 1] if vals[1][0] + 1 < len(toks) else ""
    elif len(vals) == 1:
        base, nxt = vals[0][1], toks[vals[0][0] + 1] if vals[0][0] + 1 < len(toks) else ""
    else:
        return None
    return base * V2._MULT.get(nxt, 1.0)


def parse_qty(x: Any, unit_raw: Any, cfg: ProtoConfig) -> tuple[float | None, str | None]:
    """Quantity in canonical base unit + unit category ('mass','area','rate' or None=unknown)."""
    val = parse_number_strict(x, cfg, count_like=False)
    if val is None:
        return None, None
    txt = " ".join(str(v) for v in (x if isinstance(x, str) else "", unit_raw or "") if v)
    toks = _tok(n_text(digits_ascii(txt), cfg.unicode))
    mult, cat = 1.0, None
    for w in toks:
        if w in V2._MULT and not isinstance(x, str):
            mult *= V2._MULT[w]
        if w == "per" or w == "প্রতি":
            cat = "rate"
        elif w in V2._UNITS and cat != "rate":
            u, f = V2._UNITS[w]
            mult *= f
            cat = "mass" if u == "tonne" else "area"
    return val * mult, cat


def _stem_vocab(w: str, vocab: dict) -> str | None:
    if w in vocab:
        return vocab[w]
    for suf, rep in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2 and (w[: -len(suf)] + rep) in vocab:
            return vocab[w[: -len(suf)] + rep]
    return None


def cat_tokens(field_: str, raw: Any, cfg: ProtoConfig) -> frozenset[str]:
    t = n_text(raw, cfg.unicode)
    if not t:
        return frozenset()
    if not cfg.xlang:
        return frozenset({t})
    vocab = V2._VOCAB.get(V2._FIELD_VOCAB.get(field_, ""), {})
    if t in vocab:
        return frozenset({vocab[t]})
    out = set()
    for w in re.split(r"[\s/,_&]+", t):
        w = w.strip(_EDGE)
        if not w:
            continue
        hit = next((h for c in V2._strip_bn_suffix(w) if (h := _stem_vocab(c, vocab))), None)
        out.add(hit or w)
    if field_ == "crop_name":
        out -= V2._CROP_STOP
    return frozenset(out) or frozenset({t})


# ---- gazetteer -------------------------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LocKey:
    name: str                          # normalized (translit-mapped) segment, stop words removed
    ent: tuple | None                  # canonical entity ("V",adm1) | ("D",adm1,adm2) | ("L",adm1,adm2,name) | None
    cands: frozenset                   # candidate (adm1, adm2) districts (len>1 = ambiguous)
    level: str                         # V|D|L|U (unresolved)
    skel: str = ""
    raw: str = ""


class StrictGeo:
    """Whole-name lookup in the bundled BD.txt index. No single-word fallback, no popularity pick, no skeleton in
    the strict key; ambiguity (a name shared by several districts) is reported instead of guessed."""

    def __init__(self) -> None:
        self.g = V2.get_geo()
        self.skel_units: dict[str, set[tuple[str, str]]] = {}
        for sk, hits in self.g.skel.items():
            hs = set(hits)
            hs = {h for h in hs if h[1]} | {h for h in hs if not h[1] and not any(o[0] == h[0] and o[1] for o in hs)}
            self.skel_units[sk] = hs

    def entity(self, key: str, want_division: bool = False) -> tuple[tuple | None, frozenset, str]:
        hits = self.g.name_idx.get(key, [])
        if not hits:
            return None, frozenset(), "U"
        adm2 = {(h[1], h[2]) for h in hits if h[0] == 1}
        adm1 = {(h[1], "") for h in hits if h[0] == 0}
        if want_division and adm1:
            return ("V", next(iter(adm1))[0]), frozenset(adm1), "V"
        if adm2:
            c = frozenset(adm2)
            return (("D",) + next(iter(c)), c, "D") if len(c) == 1 else (None, c, "D")
        if adm1:
            c = frozenset(adm1)
            return (("V", next(iter(c))[0]), c, "V") if len(c) == 1 else (None, c, "V")
        c = frozenset({(h[1], h[2]) for h in hits})
        return ((("L",) + next(iter(c)) + (key,)), c, "L") if len(c) == 1 else (None, c, "L")

    def key(self, raw: str, cfg: ProtoConfig) -> list[LocKey]:
        """Segment list (a multi-part reference like 'Savar, Dhaka' yields several units)."""
        out: list[LocKey] = []
        t = unicodedata.normalize("NFC", str(raw)) if cfg.unicode else str(raw)
        for seg in re.split(r"[,;/()\-–—:|]+|\s+বা\s+", t):
            seg = seg.strip()
            if not seg:
                continue
            words = [w for w in seg.split() if n_text(w, True) not in _PLACE_STOP or n_text(w, True) in _DIV_WORDS]
            want_div = any(n_text(w, True) in _DIV_WORDS for w in seg.split())
            words = [w for w in words if n_text(w, True) not in _DIV_WORDS]
            if not words:
                continue
            seg_c = " ".join(words)
            name = n_text(seg_c, cfg.unicode)
            variants = [seg_c]
            if cfg.xlang:
                variants = [V2._BN_PLACE_MAP.get(v, v) for v in V2._strip_bn_suffix(seg_c)]
                mapped = next((V2._BN_PLACE_MAP[v] for v in V2._strip_bn_suffix(seg_c) if v in V2._BN_PLACE_MAP), None)
                if mapped:
                    name = n_text(mapped, True)
            ent, cands, level, sk = None, frozenset(), "U", ""
            if cfg.gazetteer and self.g.available:
                for v in variants:
                    ent, cands, level = self.entity(V2._geo_key(v), want_div)
                    if cands:
                        break
            if name.isascii() and name:
                sk = V2.skeleton(name)
            out.append(LocKey(name=name, ent=ent, cands=cands, level=level, skel=sk, raw=seg))
        return out


@lru_cache(maxsize=1)
def strict_geo() -> StrictGeo:
    return StrictGeo()


# --------------------------------------------------------------------------- #
# Keys + matching
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Unit:
    kind: str              # num | cat | loc
    raw: str
    text: str              # short normalized text (also the identity for unparseable values)
    val: float | None = None
    ucat: str | None = None
    toks: frozenset = frozenset()
    loc: LocKey | None = None

    def ident(self):
        if self.kind == "num":
            return ("num", self.val) if self.val is not None else ("numtxt", self.text)
        if self.kind == "cat":
            return ("cat", self.toks)
        l = self.loc
        return ("loc", l.ent if l.ent else l.name)


@lru_cache(maxsize=2_000_000)
def _mk_units(field_: str, r: Any, cfg: ProtoConfig, unit_raw: Any) -> tuple:
    kind = V2.FIELD_KIND.get(field_, "cat")
    if kind in ("num", "yield"):
        if kind == "yield":
            val, uc = parse_qty(r, unit_raw, cfg)
        else:
            val, uc = parse_number_strict(r, cfg, count_like=True), None
        return (Unit("num", str(r), n_text(r, cfg.unicode)[:40], val, uc),)
    if kind == "loc":
        return tuple(Unit("loc", str(r), lk.name[:40], loc=lk) for lk in strict_geo().key(str(r), cfg))
    tk = cat_tokens(field_, r, cfg)
    return (Unit("cat", str(r), "|".join(sorted(tk))[:40], toks=tk),) if tk else ()


def make_units(field_: str, raws: list, cfg: ProtoConfig, extra: dict | None = None) -> list[Unit]:
    unit_raw = (extra or {}).get("yield_unit")
    units: list[Unit] = []
    for r in raws:
        try:
            units.extend(_mk_units(field_, r, cfg, unit_raw))
        except TypeError:          # unhashable raw value
            units.extend(_mk_units(field_, str(r), cfg, unit_raw))
    # dedupe by strict identity (v2 additionally collapses same-district locations: geo_dedupe)
    out: list[Unit] = []
    for u in units:
        if any(_strict_eq(u, o, cfg) for o in out):
            continue
        if cfg.geo_dedupe and u.kind == "loc" and any(o.loc.cands and u.loc.cands and (o.loc.cands & u.loc.cands) for o in out):
            continue
        out.append(u)
    return out


def _num_eq(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _strict_eq(a: Unit, b: Unit, cfg: ProtoConfig) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind == "num":
        if a.val is None or b.val is None:
            return a.val is None and b.val is None and bool(a.text) and a.text == b.text
        return _num_eq(a.val, b.val) and (a.ucat is None or b.ucat is None or a.ucat == b.ucat)
    if a.kind == "cat":
        return a.toks == b.toks
    la, lb = a.loc, b.loc
    if cfg.gazetteer and la.ent and lb.ent:
        return la.ent == lb.ent
    return bool(la.name) and la.name == lb.name


def _rule_accepts(rule: str, a: Unit, b: Unit, field_: str, cfg: ProtoConfig) -> bool:
    """a = prediction, b = reference. Called only after strict equality failed."""
    if a.kind != b.kind or RULE_KIND[rule] != a.kind:
        return False
    if a.kind == "num":
        if a.val is None or b.val is None:
            return False
        if a.ucat and b.ucat and a.ucat != b.ucat:
            return False
        d = abs(a.val - b.val)
        if rule == "R_NUM_REL10":
            if field_ in COUNT_FIELDS and abs(b.val) < cfg.num_tol_min_ref:
                return False
            return d <= cfg.num_tol_rel * abs(b.val)
        tol = 0.1 * abs(b.val) if field_ == "yield_value" else max(1.0, 0.1 * abs(b.val))
        return d <= tol
    if a.kind == "cat":
        if rule == "R_CAT_OVERLAP_V2":
            return bool(a.toks & b.toks)
        ia, ib = a.toks - _STOPTOK, b.toks - _STOPTOK
        return bool(ia) and bool(ib) and ia != ib and (ia < ib or ib < ia)
    la, lb = a.loc, b.loc
    amb_a, amb_b = len(la.cands) > 1, len(lb.cands) > 1
    if rule == "R_GEO_DISTRICT":
        if amb_a or amb_b or not la.cands or not lb.cands:
            return False
        da, db = next(iter(la.cands)), next(iter(lb.cands))
        return bool(da[1]) and da == db
    if rule == "R_GEO_SKEL":
        if len(la.skel) < 4 or la.skel != lb.skel:
            return False
        if (la.ent and lb.ent) or amb_a or amb_b:     # two different exact entities (Chandpura vs Chandpur) / ambiguous: no
            return False
        return len(strict_geo().skel_units.get(la.skel, ())) == 1
    if rule == "R_GEO_AMBIG":
        if not (amb_a or amb_b):
            return False
        return bool({c for c in la.cands if c[1]} & {c for c in lb.cands if c[1]})
    if rule == "R_GEO_V2LEGACY":
        ra, rb = V2.resolve_cached(la.raw), V2.resolve_cached(lb.raw)
        return bool(ra and rb and V2.geo_match(ra, rb))
    return False


def match_units(field_: str, P: list[Unit], R: list[Unit], cfg: ProtoConfig):
    """Two-pass one-to-one matching. Returns (matches[(pi, ri, rule|None)], unmatched_p, unmatched_r)."""
    up, ur, out = set(), set(), []
    for ri, r in enumerate(R):
        for pi, p in enumerate(P):
            if pi not in up and _strict_eq(p, r, cfg):
                out.append((pi, ri, None))
                up.add(pi)
                ur.add(ri)
                break
    kind = V2.FIELD_KIND.get(field_, "cat")
    kind = "num" if kind in ("num", "yield") else kind
    for rule in RULE_ORDER:
        if rule not in cfg.rules or RULE_KIND[rule] != kind:
            continue
        for ri, r in enumerate(R):
            if ri in ur:
                continue
            for pi, p in enumerate(P):
                if pi not in up and _rule_accepts(rule, p, r, field_, cfg):
                    out.append((pi, ri, rule))
                    up.add(pi)
                    ur.add(ri)
                    break
    return out, [i for i in range(len(P)) if i not in up], [i for i in range(len(R)) if i not in ur]


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #

@dataclass
class Ev:
    aid: str
    etype: str
    idx: int
    fields: dict[str, list]
    rels: list
    text: str
    extra: dict
    v2: Any = None


def _mk_ref(ev: dict) -> Ev:
    r = V2.build_ref(ev)
    return Ev(r.article_id, r.event_type, int(ev.get("event_index") or 0), {k: list(v) for k, v in r.fields.items()}, [], r.text,
              {"yield_unit": ev.get("yield_unit")}, r)


def _mk_pred(p: dict) -> Ev:
    q = V2.build_pred(p)
    return Ev(q.article_id, q.event_type, 0, {k: list(v) for k, v in q.fields.items()}, list(q.rels), q.text, {}, q)


def _merge(evs: list[Ev], majority: bool) -> Ev:
    f: dict[str, list] = defaultdict(list)
    for e in evs:
        for k, v in e.fields.items():
            f[k].extend(v)
    rels = [r for e in evs for r in e.rels]
    typ = Counter(e.etype for e in evs).most_common(1)[0][0] if majority else evs[0].etype
    ex = {}
    for e in evs:
        ex.update({k: v for k, v in e.extra.items() if v})
    return Ev(evs[0].aid, typ, 0, dict(f), rels, " ".join(e.text for e in evs), ex, None)


_TS = lambda t: set(n_text(t, True).split())  # noqa: E731


def _blind_sim(p: Ev, r: Ev) -> float:
    a, b = _TS(p.text), _TS(r.text)
    return 0.8 * (len(a & b) / len(a | b) if a | b else 0.0) + 0.2 / (1 + r.idx)


def align(ps: list[Ev], rs: list[Ev], cfg: ProtoConfig):
    if not ps or not rs:
        return [], list(range(len(ps))), list(range(len(rs)))
    from scipy.optimize import linear_sum_assignment
    if cfg.align_features == "v2":
        if len(ps) == 1 and len(rs) == 1:
            return [(0, 0)], [], []
        S = np.array([[V2._sim(p.v2, r.v2) for r in rs] for p in ps])
        keep = lambda s: s >= 0.2  # noqa: E731
    else:
        S = np.array([[_blind_sim(p, r) for r in rs] for p in ps])
        keep = lambda s: True  # noqa: E731
    ri, ci = linear_sum_assignment(-S)
    pairs = [(int(i), int(j)) for i, j in zip(ri, ci) if keep(S[i, j])]
    mp, mr = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(len(ps)) if i not in mp], [j for j in range(len(rs)) if j not in mr]


# --------------------------------------------------------------------------- #
# Scoring one article
# --------------------------------------------------------------------------- #

_V2_SHADOW = True


def _pref(tag: str | None) -> list[str]:
    return [""] + ([f"T.{tag}."] if tag else [])


def _log(cases, aid, ev_idx, scope, name, status, rule, p: Unit | None, r: Unit | None, extra=None):
    if cases is None:
        return
    d = {"article_id": aid, "ref_event": ev_idx, "scope": scope, "name": name, "status": status, "rule": rule or "",
         "pred_raw": p.raw if p else "", "ref_raw": r.raw if r else "",
         "pred_norm": (p.text if p else ""), "ref_norm": (r.text if r else ""),
         "pred_val": (p.val if p else None), "ref_val": (r.val if r else None),
         "pred_loc": (p.loc.ent if (p and p.loc) else None), "ref_loc": (r.loc.ent if (r and r.loc) else None)}
    if extra:
        d.update(extra)
    cases.append(d)


def score_pair(p: Ev | None, r: Ev | None, cfg: ProtoConfig, ctr: Counter, cases: list | None, aid: str,
               paired: bool) -> None:
    tag = r.etype if r else "pred_unmatched"
    pre = _pref(tag)
    ev_idx = r.idx if r else -1
    shadow = cases is not None and _V2_SHADOW
    for f in ALL_FIELDS:
        P = make_units(f, p.fields.get(f, []), cfg, p.extra) if p else []
        R = make_units(f, r.fields.get(f, []), cfg, r.extra) if r else []
        m, up, ur = match_units(f, P, R, cfg)
        for q in pre:
            ctr[f"{q}f.{f}.tp"] += len(m)
            ctr[f"{q}f.{f}.ref"] += len(R)
            ctr[f"{q}f.{f}.pred"] += len(P)
            if paired and R and not P:
                ctr[f"{q}f.{f}.ref_missing"] += len(R)
            if paired and R and P:
                ctr[f"{q}f.{f}.ref_pred_present"] += len(R)
        if m:
            for pi, ri, rule in m:
                if rule:
                    ctr[f"rule.{rule}.f.{f}"] += 1
                    ctr[f"rule.{rule}.all"] += 1
                _log(cases, aid, ev_idx, "field", f, "relaxed" if rule else "strict", rule, P[pi], R[ri])
        if f in COUNT_FIELDS:
            ctr[f"nz.{f}.ref_zero"] += sum(1 for u in R if u.val == 0)
            ctr[f"nz.{f}.pred_zero"] += sum(1 for u in P if u.val == 0)
            ctr[f"nz.{f}.ref_null_pred_zero"] += sum(1 for u in P if u.val == 0) if (r is not None and not R) else 0
        if cases is not None:
            for k, (pi, ri) in enumerate(zip(up, ur)):
                _log(cases, aid, ev_idx, "field", f, "paired_reject", "", P[pi], R[ri])
            for pi in up[len(ur):]:
                _log(cases, aid, ev_idx, "field", f, "unmatched_pred", "", P[pi], None, {"n_pred": len(P), "n_ref": len(R), "paired": paired})
            for ri in ur[len(up):]:
                _log(cases, aid, ev_idx, "field", f, "unmatched_ref", "", None, R[ri], {"n_pred": len(P), "n_ref": len(R), "paired": paired})
            if shadow and up and ur:
                for pi in up:
                    for ri in ur:
                        if _v2_accepts(f, P[pi].raw, R[ri].raw):
                            _log(cases, aid, ev_idx, "field", f, "v2_only_accept", "", P[pi], R[ri])
    # relations (only comparable labels; head is NOT scored -- see audit D-REL-HEAD)
    pred_by: dict[str, list] = defaultdict(list)
    if p:
        for rel, tail in p.rels:
            if rel in COMPARABLE_REL and tail is not None:
                pred_by[rel].append(tail)
            else:
                ctr[f"excl_pred_rel.{rel}"] += 1
    for rel, fld in COMPARABLE_REL.items():
        P = make_units(fld, pred_by.get(rel, []), cfg, p.extra if p else None)
        R = make_units(fld, r.fields.get(fld, []), cfg, r.extra) if r else []
        m, up, ur = match_units(fld, P, R, cfg)
        for q in pre:
            ctr[f"{q}r.{rel}.tp"] += len(m)
            ctr[f"{q}r.{rel}.ref"] += len(R)
            ctr[f"{q}r.{rel}.pred"] += len(P)
        for pi, ri, rule in m:
            if rule:
                ctr[f"rule.{rule}.r.{rel}"] += 1
                ctr[f"rule.{rule}.all"] += 1
            _log(cases, aid, ev_idx, "rel", rel, "relaxed" if rule else "strict", rule, P[pi], R[ri])
        if cases is not None:
            for pi in up:
                _log(cases, aid, ev_idx, "rel", rel, "spurious_relation", "", P[pi], None, {"n_pred": len(P), "n_ref": len(R), "paired": paired})


def _v2_accepts(field_: str, a: str, b: str) -> bool:
    try:
        return bool(V2._match(field_, V2._key(field_, a, True), V2._key(field_, b, True), True))
    except Exception:
        return False


def score_article(ps: list[Ev], rs: list[Ev], cfg: ProtoConfig, cases: list | None, aid: str) -> Counter:
    ctr: Counter = Counter()
    ctr["art.n"] += 1
    if cfg.align == "article":
        mr = [_merge(rs, True)] if rs else []
        mp = [_merge(ps, False)] if ps else []
        pairs = [(0, 0)] if (mp and mr) else []
        rs_eff, ps_eff = mr, mp
    else:
        rs_eff, ps_eff = rs, ps
        pairs, up, ur = align(ps, rs, cfg)
    for r in rs:
        ctr["cov.events"] += 1
        ctr[f"cov.type.{r.etype}"] += 1
        for f in r.fields:
            ctr[f"cov.{f}"] += 1
    ctr["ev.ref"] += len(rs_eff)
    ctr["ev.pred"] += len(ps_eff)
    for p in ps_eff:
        ctr[f"pred.type.{p.etype}"] += 1
    for r in rs_eff:
        ctr[f"ref.type.{r.etype}"] += 1
    for i, j in pairs:
        p, r = ps_eff[i], rs_eff[j]
        ctr["ev.matched"] += 1
        ctr["ev.matched_typed"] += int(p.etype == r.etype)
        if p.etype != "unknown":
            ctr["ev.matched_known"] += 1
            ctr["ev.matched_known_typed"] += int(p.etype == r.etype)
        ctr[f"conf.{r.etype}|{p.etype}"] += 1
        score_pair(p, r, cfg, ctr, cases, aid, True)
    if cfg.align == "event":
        up = [i for i in range(len(ps_eff)) if i not in {a for a, _ in pairs}]
        ur = [j for j in range(len(rs_eff)) if j not in {b for _, b in pairs}]
    else:
        up = [i for i in range(len(ps_eff)) if not pairs]
        ur = [j for j in range(len(rs_eff)) if not pairs]
    for i in up:
        ctr["ev.unmatched_pred"] += 1
        score_pair(ps_eff[i], None, cfg, ctr, cases, aid, False)
    for j in ur:
        ctr["ev.unmatched_ref"] += 1
        ctr[f"unmatched_ref_type.{rs_eff[j].etype}"] += 1
        score_pair(None, rs_eff[j], cfg, ctr, cases, aid, False)
    return ctr


def prepare(preds: list[dict], silver: list[dict]):
    refs_by: dict[str, list[Ev]] = defaultdict(list)
    for e in silver:
        if e.get("article_id"):
            refs_by[str(e["article_id"])].append(_mk_ref(e))
    preds_by: dict[str, list[Ev]] = defaultdict(list)
    for p in preds:
        if p.get("article_id"):
            preds_by[str(p["article_id"])].append(_mk_pred(p))
    return refs_by, preds_by


def run_protocol(cfg: ProtoConfig, refs_by, preds_by, collect_cases: bool = False):
    per: dict[str, Counter] = {}
    cases: list | None = [] if collect_cases else None
    for aid in sorted(refs_by):
        per[aid] = score_article(preds_by.get(aid, []), refs_by[aid], cfg, cases, aid)
    return per, cases


# --------------------------------------------------------------------------- #
# P0 (legacy) per-article contributions -- same arithmetic as e2e_v2.legacy_scoring
# --------------------------------------------------------------------------- #

def p0_counters(preds: list[dict], silver: list[dict]) -> dict[str, Counter]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for ev in silver:
        if ev.get("article_id"):
            by_id[ev["article_id"]].append(ev)
    out: dict[str, Counter] = {}
    for p in preds:
        aid = p.get("article_id")
        if not aid or aid not in by_id:
            continue
        r = V2._legacy_merge(by_id[aid])
        c = Counter()
        c["n"] = 1
        c["type_ok"] = int(V2.lnorm(r.get("event_type", "")) == V2.lnorm(p.get("event_type", "unknown")))
        gold = V2._legacy_silver_values(r, V2._LEGACY_ENTITY_KEYS)
        c["locx_f1"] = V2._legacy_set_prf(p.get("locations", []), gold, False)[2]
        c["locp_f1"] = V2._legacy_set_prf(p.get("locations", []), gold, True)[2]
        gold_r = {(rn, V2.lnorm(v)) for f, rn in V2._LEGACY_FIELD2REL.items() for v in V2._legacy_silver_values(r, [f])}
        pr = {(x["relation"], V2.lnorm(x["tail"])) for x in p.get("relations", [])}
        m = lambda a, b: a[0] == b[0] and (a[1] in b[1] or b[1] in a[1])  # noqa: E731
        tp_p = sum(1 for x in pr if any(m(x, g) for g in gold_r))
        tp_g = sum(1 for g in gold_r if any(m(x, g) for x in pr))
        prec = tp_p / len(pr) if pr else (1.0 if not gold_r else 0.0)
        rc = tp_g / len(gold_r) if gold_r else 1.0
        c["rel_f1"] = 2 * prec * rc / (prec + rc) if prec + rc else 0.0
        attrs = p.get("attributes", {})
        for f, keys in V2._LEGACY_FIELD_KEYS.items():
            g = V2._legacy_silver_values(r, keys)
            if not g:
                continue
            got = attrs.get(f)
            got_l = [V2.lnorm(x) for x in (got if isinstance(got, list) else [got])] if got is not None else []
            c["field_n"] += 1
            c["field_hit"] += int(any(V2.lnorm(x) in got_l for x in g))
        out.setdefault(aid, Counter()).update(c)
    return out


# --------------------------------------------------------------------------- #
# Metrics from summed counters (works on scalars and on arrays of bootstrap draws)
# --------------------------------------------------------------------------- #

def _ratio(n, d):
    n, d = np.asarray(n, float), np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)


def _f1(p, r):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((p + r) > 0, 2 * p * r / (p + r), np.where(np.isnan(p + r), np.nan, 0.0))


class _T:
    """Counter-like mapping returning zeros for missing keys; values are arrays."""
    def __init__(self, d: dict, size: int):
        self.d, self.size = d, size

    def __getitem__(self, k):
        return self.d.get(k, np.zeros(self.size))

    def keys(self):
        return self.d.keys()


Row = tuple  # (metric, scope, value, numerator, denominator, notes)


def prf_rows(T, pre: str, name: str, metric: str, scope: str, notes: str = "") -> list[Row]:
    tp, ref, pred = T[f"{pre}{name}.tp"], T[f"{pre}{name}.ref"], T[f"{pre}{name}.pred"]
    p, r = _ratio(tp, pred), _ratio(tp, ref)
    return [(f"{metric}_precision", scope, p, tp, pred, notes), (f"{metric}_recall", scope, r, tp, ref, notes),
            (f"{metric}_f1", scope, _f1(p, r), tp, ref + pred, notes + " (num=tp; den=ref+pred shown)")]


def metrics_p0(T, cfg) -> list[Row]:
    n = T["n"]
    return [("type_accuracy", "all", _ratio(T["type_ok"], n), T["type_ok"], n, "legacy: one merged reference per article, majority event_type; crop_report counted wrong"),
            ("location_f1_exact", "all", _ratio(T["locx_f1"], n), T["locx_f1"], n, "macro mean of per-pair F1; raw NFC+lower strings; empty-gold => recall 1.0"),
            ("location_f1_partial", "all", _ratio(T["locp_f1"], n), T["locp_f1"], n, "substring match"),
            ("relation_f1", "all", _ratio(T["rel_f1"], n), T["rel_f1"], n, "macro mean of per-pair F1; substring tails; synthesised gold relations"),
            ("field_match_rate", "all", _ratio(T["field_hit"], T["field_n"]), T["field_hit"], T["field_n"], "any-gold-value-in-prediction hit over legacy-scored fields (denominator = field comparisons)")]


def metrics_proto(T, cfg: ProtoConfig) -> list[Row]:
    rows: list[Row] = []
    A = rows.append
    ev_p, ev_r, ev_m = T["ev.pred"], T["ev.ref"], T["ev.matched"]
    unit = "article" if cfg.align == "article" else "event"
    for nm, tp, den_p in (("event_detection", ev_m, ev_p), ("event_detection_typed", T["ev.matched_typed"], ev_p),
                          ("event_detection_excl_unknown", T["ev.matched_known"], ev_p - T["pred.type.unknown"]),
                          ("event_detection_typed_excl_unknown", T["ev.matched_known_typed"], ev_p - T["pred.type.unknown"])):
        p, r = _ratio(tp, den_p), _ratio(tp, ev_r)
        note = f"unit={unit}; aligned pair counts as detected" + ("; type must agree" if "typed" in nm else "") + ("; 'unknown'-typed predictions removed from denominator" if "excl" in nm else "")
        A((f"{nm}_precision", "all", p, tp, den_p, note))
        A((f"{nm}_recall", "all", r, tp, ev_r, note))
        A((f"{nm}_f1", "all", _f1(p, r), tp, ev_r, note))
    # event type (aligned pairs only)
    conf = {tuple(k[5:].split("|", 1)): k for k in T.keys() if k.startswith("conf.")}
    g = lambda r_, p_: T[conf[(r_, p_)]] if (r_, p_) in conf else np.zeros(T.size)  # noqa: E731
    f1s = []
    tp_s = np.zeros(T.size); n_s = np.zeros(T.size)
    for c in SUPPORTED:
        tp = g(c, c)
        n_ref = sum((g(c, pp) for (rr, pp) in conf if rr == c), np.zeros(T.size))
        n_pred = sum((g(rr, c) for (rr, pp) in conf if pp == c and rr in SUPPORTED), np.zeros(T.size))
        p, r = _ratio(tp, n_pred), _ratio(tp, n_ref)
        f = _f1(p, r)
        f1s.append(f)
        tp_s, n_s = tp_s + tp, n_s + n_ref
        nt = "aligned pairs only; precision denominator = predictions of the class whose reference class is supported (excl. crop_report refs)"
        A(("type_precision", f"class:{c}", p, tp, n_pred, nt))
        A(("type_recall", f"class:{c}", r, tp, n_ref, nt))
        A(("type_f1", f"class:{c}", f, tp, n_ref, nt))
    A(("type_macro_f1", "supported_classes", np.nanmean(np.vstack(f1s), axis=0), np.nan, np.nan, "mean of 3 class F1 (accident, disaster, crime)"))
    A(("type_micro_f1", "supported_classes", _ratio(tp_s, n_s), tp_s, n_s, "= accuracy over aligned pairs with supported reference class"))
    allm = sum((T[k] for k in conf.values()), np.zeros(T.size))
    allok = sum((g(c, c) for c in TYPES_ALL if (c, c) in conf), np.zeros(T.size))
    A(("type_accuracy_incl_unsupported", "all_aligned", _ratio(allok, allm), allok, allm, "crop_report refs counted wrong (classifier has no such label)"))
    # crop_report separately (keyword fallback only)
    cr_tp = g("crop_report", "crop_report")
    cr_ref = sum((g("crop_report", pp) for (rr, pp) in conf if rr == "crop_report"), np.zeros(T.size))
    cr_pred = sum((g(rr, "crop_report") for (rr, pp) in conf if pp == "crop_report"), np.zeros(T.size))
    p, r = _ratio(cr_tp, cr_pred), _ratio(cr_tp, cr_ref)
    A(("type_precision", "class:crop_report(unsupported)", p, cr_tp, cr_pred, "keyword fallback; NOT a trained class"))
    A(("type_recall", "class:crop_report(unsupported)", r, cr_tp, cr_ref, "keyword fallback; NOT a trained class"))
    A(("type_f1", "class:crop_report(unsupported)", _f1(p, r), cr_tp, cr_ref, "keyword fallback; NOT a trained class"))
    # fields
    tp_h = sum((T[f"f.{f}.tp"] for f in HEADLINE_FIELDS), np.zeros(T.size))
    ref_h = sum((T[f"f.{f}.ref"] for f in HEADLINE_FIELDS), np.zeros(T.size))
    pred_h = sum((T[f"f.{f}.pred"] for f in HEADLINE_FIELDS), np.zeros(T.size))
    A(("field_match_rate", "headline_fields_micro", _ratio(tp_h, ref_h), tp_h, ref_h, "micro recall over reference values of 8 headline fields (excl. location); denominator = ALL reference values incl. unmatched events"))
    pm, rm = _ratio(tp_h, pred_h), _ratio(tp_h, ref_h)
    A(("field_f1", "headline_fields_micro", _f1(pm, rm), tp_h, ref_h + pred_h, "micro F1"))
    nev = T["cov.events"]
    for f in ALL_FIELDS:
        rws = prf_rows(T, "f.", f, "field", f"field:{f}", "")
        for m_, s_, v, n_, d_, nt in rws:
            A((m_, s_, v, n_, d_, nt))
        A(("field_coverage", f"field:{f}", _ratio(T[f"cov.{f}"], nev), T[f"cov.{f}"], nev, "share of reference events carrying the field"))
        A(("field_missing_rate", f"field:{f}", _ratio(T[f"f.{f}.ref_missing"], T[f"f.{f}.ref_missing"] + T[f"f.{f}.ref_pred_present"]),
           T[f"f.{f}.ref_missing"], T[f"f.{f}.ref_missing"] + T[f"f.{f}.ref_pred_present"], "reference values in aligned pairs where the prediction has NO value for the field"))
    # relations
    tp_r = sum((T[f"r.{r}.tp"] for r in COMPARABLE_REL), np.zeros(T.size))
    ref_r = sum((T[f"r.{r}.ref"] for r in COMPARABLE_REL), np.zeros(T.size))
    pred_r = sum((T[f"r.{r}.pred"] for r in COMPARABLE_REL), np.zeros(T.size))
    pr_, rr_ = _ratio(tp_r, pred_r), _ratio(tp_r, ref_r)
    nt = "only comparable relations; head not scored; relation values duplicate field values (not independent evidence)"
    A(("relation_precision", "micro", pr_, tp_r, pred_r, nt)); A(("relation_recall", "micro", rr_, tp_r, ref_r, nt)); A(("relation_f1", "micro", _f1(pr_, rr_), tp_r, ref_r + pred_r, nt))
    for rel in COMPARABLE_REL:
        for m_, s_, v, n_, d_, nt2 in prf_rows(T, "r.", rel, "relation", f"relation:{rel}", ""):
            A((m_, s_, v, n_, d_, nt2))
    # location
    for m_, s_, v, n_, d_, nt2 in prf_rows(T, "f.", "location", "location", "all", "units = place segments (reference 'Savar, Dhaka' = 2 units)"):
        A((m_, s_, v, n_, d_, nt2))
    A(("location_preds_per_ref", "all", _ratio(T["f.location.pred"], T["f.location.ref"]), T["f.location.pred"], T["f.location.ref"], "predicted location units / reference location units"))
    # unsupported / missing
    A(("unsupported_prediction_rate", "pred_type=unknown", _ratio(T["pred.type.unknown"], ev_p), T["pred.type.unknown"], ev_p, "prediction records with no event type"))
    A(("unsupported_prediction_rate", "pred_type=crop_report(keyword)", _ratio(T["pred.type.crop_report"], ev_p), T["pred.type.crop_report"], ev_p, "keyword-fallback type outside the 3-label classifier"))
    A(("unsupported_reference_rate", "ref_type=crop_report", _ratio(T["ref.type.crop_report"], ev_r), T["ref.type.crop_report"], ev_r, "reference events the 3-label classifier cannot produce"))
    # by category
    for c in ("accident", "disaster", "crime", "crop_report", "pred_unmatched"):
        pre = f"T.{c}."
        tp_c = sum((T[f"{pre}f.{f}.tp"] for f in HEADLINE_FIELDS), np.zeros(T.size))
        ref_c = sum((T[f"{pre}f.{f}.ref"] for f in HEADLINE_FIELDS), np.zeros(T.size))
        if c != "pred_unmatched":
            A(("field_match_rate", f"category:{c}", _ratio(tp_c, ref_c), tp_c, ref_c, "headline fields, micro, reference events of this type"))
            for m_, s_, v, n_, d_, nt2 in prf_rows(T, pre, "f.location", "location", f"category:{c}", ""):
                if m_ == "location_f1":
                    A((m_, s_, v, n_, d_, nt2))
            A(("event_recall", f"category:{c}", _ratio(T[f"cov.type.{c}"] - T[f"unmatched_ref_type.{c}"], T[f"cov.type.{c}"]) if cfg.align == "event" else np.nan,
               T[f"cov.type.{c}"] - T[f"unmatched_ref_type.{c}"], T[f"cov.type.{c}"], "aligned reference events / reference events of the type"))
    for k in sorted(k for k in T.keys() if k.startswith("excl_pred_rel.")):
        A(("excluded_pred_relations", "rel:" + k.split(".", 1)[1], T[k], T[k], np.nan, "predicted relations with no comparable silver field: not scored (see EXCLUDED_REL)"))
    # relaxed attribution
    for rule in RULE_ORDER:
        if rule in cfg.rules:
            A(("relaxed_only_accepts", f"rule:{rule}", T[f"rule.{rule}.all"], T[f"rule.{rule}.all"], np.nan, RULE_DOC[rule]))
    return rows


def write_rows_note(rows):  # pragma: no cover
    return rows


# --------------------------------------------------------------------------- #
# Aggregation + bootstrap
# --------------------------------------------------------------------------- #

def to_matrix(per: dict[str, Counter]):
    ids = sorted(per)
    keys = sorted({k for c in per.values() for k in c})
    kidx = {k: i for i, k in enumerate(keys)}
    M = np.zeros((len(ids), len(keys)))
    for i, a in enumerate(ids):
        for k, v in per[a].items():
            M[i, kidx[k]] = v
    return ids, keys, M


def evaluate_counters(per: dict[str, Counter], metric_fn, cfg, B: int = 1000, seed: int = 13):
    """Return list of dict rows with point estimate + percentile 95% CI (bootstrap over ARTICLES)."""
    ids, keys, M = to_matrix(per)
    N = len(ids)
    point = _T({k: np.array([M[:, i].sum()]) for i, k in enumerate(keys)}, 1)
    prow = metric_fn(point, cfg)
    ci = {}
    if B and N:
        rng = np.random.default_rng(seed)
        draws = np.zeros((B, len(keys)))
        for b0 in range(0, B, 100):
            nb = min(100, B - b0)
            W = rng.multinomial(N, np.full(N, 1.0 / N), size=nb).astype(np.float32)
            draws[b0:b0 + nb] = W @ M.astype(np.float32)
        boot = _T({k: draws[:, i] for i, k in enumerate(keys)}, B)
        brow = metric_fn(boot, cfg)
        for (m, s, v, *_), (m2, s2, bv, *_r) in zip(prow, brow):
            a = np.asarray(bv, float)
            a = a[~np.isnan(a)]
            ci[(m, s)] = (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))) if len(a) > B * 0.5 else (float("nan"), float("nan"))
    out = []
    for m, s, v, num, den, note in prow:
        lo, hi = ci.get((m, s), (float("nan"), float("nan")))
        out.append({"metric": m, "scope": s, "value": float(np.asarray(v).ravel()[0]), "ci_lo": lo, "ci_hi": hi, "n": N,
                    "numerator": float(np.asarray(num).ravel()[0]) if num is not None else float("nan"),
                    "denominator": float(np.asarray(den).ravel()[0]) if den is not None else float("nan"), "notes": note})
    return out


def run_all(preds, silver, protocols=("P0_original", "P1_strict_normalized", "P2_event_aligned_strict", "P3_relaxed"),
            B=1000, seed=13, collect_cases=False, overrides: dict | None = None):
    refs_by, preds_by = prepare(preds, silver)
    rows, cases_by = [], {}
    for name in protocols:
        if name == "V2_REPLAY":          # e2e_v2 itself, point estimates only (its own units/denominators)
            res = V2.evaluate(preds, silver, V2.ScoreConfig(), n_boot=0)
            for variant in ("relaxed", "exact"):
                f, rl = res["fields"][variant], res["relations"][variant]
                for m, v, nu, de in (("field_match_rate", f["micro_accuracy_on_refs"], None, f["micro_n_ref"]),
                                     ("relation_f1", rl["micro"]["f1"], rl["micro"]["tp"], rl["micro"]["n_ref"]),
                                     ("location_f1", f["location"]["f1"], f["location"]["tp"], f["location"]["n_ref"])):
                    rows.append({"protocol": "V2_REPLAY", "metric": m, "scope": f"e2e_v2 variant={variant}", "value": float(v), "ci_lo": float("nan"),
                                 "ci_hi": float("nan"), "n": res["input"]["n_ref_articles"], "numerator": float("nan") if nu is None else float(nu),
                                 "denominator": float(de), "notes": "e2e_v2.evaluate point estimate; v2 units (location = whole reference string); no CI here"})
            rows.append({"protocol": "V2_REPLAY", "metric": "type_accuracy", "scope": "supported_classes", "value": float(res["event_type"]["accuracy_supported_classes"]),
                         "ci_lo": float("nan"), "ci_hi": float("nan"), "n": res["input"]["n_ref_articles"], "numerator": float("nan"),
                         "denominator": float(res["event_type"]["n_supported_aligned"]), "notes": "e2e_v2 headline: crop_report refs excluded from the denominator"})
            continue
        cfg = PROTOCOLS[name] if name in PROTOCOLS else {"P3_v2_compat": V2_COMPAT}[name]
        if overrides and name in overrides:
            cfg = replace(cfg, **overrides[name])
        if name == "P0_original":
            per = p0_counters(preds, silver)
            res = evaluate_counters(per, metrics_p0, cfg, B, seed)
        else:
            per, cases = run_protocol(cfg, refs_by, preds_by, collect_cases)
            cases_by[name] = cases
            res = evaluate_counters(per, metrics_proto, cfg, B, seed)
        for r in res:
            rows.append({"protocol": name, **r})
    return rows, cases_by


COLS = ["protocol", "metric", "scope", "value", "ci_lo", "ci_hi", "n", "numerator", "denominator", "notes"]


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            r = dict(r)
            for k in ("value", "ci_lo", "ci_hi", "numerator", "denominator"):
                v = r[k]
                r[k] = "" if (v is None or (isinstance(v, float) and np.isnan(v))) else (round(v, 6) if k in ("value", "ci_lo", "ci_hi") else v)
            w.writerow({c: r.get(c, "") for c in COLS})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--silver", required=True)
    ap.add_argument("--out", required=True, help="writes <out>/12_STRICT_RELAXED_EVALUATION.csv")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--protocols", default="P0_original,P1_strict_normalized,P2_event_aligned_strict,P3_relaxed,P3_v2_compat,V2_REPLAY")
    a = ap.parse_args(argv)
    preds, silver = V2.load_jsonl(a.predictions), V2.load_silver(a.silver)
    rows, _ = run_all(preds, silver, tuple(a.protocols.split(",")), a.bootstrap, a.seed)
    write_csv(rows, Path(a.out) / "12_STRICT_RELAXED_EVALUATION.csv")
    json.dump({"protocols": {k: asdict(v) for k, v in PROTOCOLS.items()}, "rules": RULE_DOC},
              (Path(a.out) / "e2e_protocols_config.json").open("w"), indent=2)
    for r in rows:
        if r["metric"] in ("type_accuracy", "field_match_rate", "relation_f1", "location_f1", "location_f1_exact") and (r["scope"] in ("all", "headline_fields_micro", "micro") or r["protocol"] == "V2_REPLAY"):
            print(f'{r["protocol"]:28s} {r["metric"]:22s} {r["scope"][:24]:24s} {r["value"]:.3f} [{r["ci_lo"]:.3f},{r["ci_hi"]:.3f}]')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
