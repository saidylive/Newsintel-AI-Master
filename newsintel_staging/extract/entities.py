"""Entity assembly, relation marking, and the event schema.

The deterministic core between the models: it takes raw NER spans (from an
injected model) and turns them into clean entities (dictionary fill, adjacent
merge, punctuation strip, fragment drop), marks entity pairs for the RE model,
maps relations to attributes, and validates against a KG. No torch here — the
NER/RE model calls are injected by the driver.
"""
from __future__ import annotations

import re

from .normalize import PUNCT, canon_entity, norm

# --------------------------------------------------------------------------- #
# Event schema — one config entry per event type (edit here, not code)
# --------------------------------------------------------------------------- #

EVENT_SCHEMA: dict[str, dict] = {
    "accident": {"triggers": ["সংঘর্ষ", "দুর্ঘটনা", "ধাক্কা", "নিহত", "accident", "collision", "crash"],
                 "attributes": {"deaths": "HAS_DEATH_COUNT", "injuries": "HAS_INJURY_COUNT",
                                "vehicles": "INVOLVES_VEHICLE"}},
    "crime": {"triggers": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "গ্রেপ্তার", "মাদক",
                           "murder", "theft", "robbery", "arrest", "rape"],
              "attributes": {"crime_type": "HAS_CRIME_TYPE", "arrested_by": "ARRESTED_BY",
                             "deaths": "HAS_DEATH_COUNT"}},
    "disaster": {"triggers": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন",
                             "flood", "cyclone", "fire", "earthquake"],
                 "attributes": {"disaster_type": "HAS_DISASTER_TYPE", "deaths": "HAS_DEATH_COUNT",
                                "affected": "HAS_AFFECTED_COUNT", "damaged": "HAS_DAMAGE_COUNT"}},
}

TYPE2REL = {"LOCATION": "OCCURRED_IN", "DATE": "OCCURRED_ON", "VEHICLE": "INVOLVES_VEHICLE",
            "PERSON": "INVOLVES_PERSON", "ORG": "INVOLVES_ORG", "CRIME_TYPE": "HAS_CRIME_TYPE",
            "DISASTER_TYPE": "HAS_DISASTER_TYPE"}
REL2TYPE = {v: k for k, v in TYPE2REL.items()}

WEAK_DICTS = {
    "VEHICLE": ["বাস", "ট্রাক", "মোটরসাইকেল", "প্রাইভেটকার", "অটোরিকশা", "car", "bus", "truck", "motorcycle"],
    "DISASTER_TYPE": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন", "flood", "cyclone", "fire", "earthquake"],
    "CRIME_TYPE": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "প্রতারণা", "মাদক", "murder", "theft", "robbery", "fraud", "drug"],
    "LOCATION": ["ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "সাভার",
                 "Dhaka", "Chattogram", "Sylhet", "Rajshahi", "Khulna", "Barishal", "Rangpur", "Savar"],
}

_SENT_SPLIT = re.compile(r"(?<=[।.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(norm(text)) if s.strip()]


# --------------------------------------------------------------------------- #
# NER assembly
# --------------------------------------------------------------------------- #


def ner_dictionary(sentence: str) -> list[dict]:
    ents = []
    for etype, entries in WEAK_DICTS.items():
        for entry in entries:
            for m in re.finditer(re.escape(entry) + r"[ঀ-৿]{0,3}", sentence, re.IGNORECASE):
                ents.append({"text": m.group(0), "type": etype, "start": m.start(),
                             "end": m.end(), "score": 0.5})
    return ents


def merge_adjacent(ents: list[dict], sentence: str, max_gap: int = 2) -> list[dict]:
    """Stitch adjacent same-type spans, re-slicing the surface from the original
    sentence so sub-word fragments rejoin (cyclo+ne → cyclone)."""
    merged: list[dict] = []
    for e in sorted(ents, key=lambda x: x["start"]):
        if merged and e["type"] == merged[-1]["type"] and 0 <= e["start"] - merged[-1]["end"] <= max_gap:
            prev = merged[-1]
            prev["end"] = max(prev["end"], e["end"])
            prev["score"] = min(prev["score"], e["score"])
            prev["text"] = sentence[prev["start"]:prev["end"]].strip()
        else:
            merged.append({**e, "text": sentence[e["start"]:e["end"]].strip()})
    return [e for e in merged if e["text"]]


def strip_punct_span(e: dict) -> dict | None:
    """Trim punctuation off a span, keeping start/end consistent with the text."""
    t = e["text"]
    lead = len(t) - len(t.lstrip(PUNCT))
    t2 = t.strip(PUNCT)
    if not t2:
        return None
    e["start"] += lead
    e["end"] = e["start"] + len(t2)
    e["text"] = t2
    return e


def is_fragment(text: str, etype: str) -> bool:
    """A 1-char span is never a real place/person/org — it's tokenizer debris.
    Numbers are exempt ('৫' is a valid NUMBER)."""
    t = text.strip()
    if not t:
        return True
    if etype in ("NUMBER", "QUANTITY"):
        return False
    return len(t) < 2


def assemble_entities(sentence: str, model_out: list[dict]) -> list[dict]:
    """Combine model spans + dictionary fill + adjacent-merge + clean-up for one
    sentence. ``model_out`` is the raw HF token-classification output (dicts with
    ``word``/``entity_group``/``start``/``end``/``score``)."""
    ents = [{"text": e["word"].strip(), "type": e["entity_group"], "start": int(e["start"]),
             "end": int(e["end"]), "score": round(float(e["score"]), 4)} for e in model_out]
    taken = [(e["start"], e["end"]) for e in ents]
    for e in ner_dictionary(sentence):          # dict entities fill gaps (no overlaps)
        if not any(s < e["end"] and e["start"] < t for s, t in taken):
            ents.append(e)
    merged = merge_adjacent(ents, sentence)
    cleaned = [x for x in (strip_punct_span(e) for e in merged) if x is not None]
    return [e for e in cleaned if not is_fragment(e["text"], e["type"])]


# --------------------------------------------------------------------------- #
# Event typing + relations
# --------------------------------------------------------------------------- #


def detect_event_type(text: str, schema: dict = EVENT_SCHEMA) -> tuple[str | None, int]:
    """Trigger-word heuristic fallback (a trained classifier overrides this)."""
    scores = {et: sum(text.count(t) for t in cfg["triggers"]) for et, cfg in schema.items()}
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] > 0 else (None, 0)


def find_trigger(sentence: str, event_type: str, schema: dict = EVENT_SCHEMA) -> str | None:
    for trig in schema[event_type]["triggers"]:
        m = re.search(re.escape(trig) + r"[^\s।,.!?]*", sentence)
        if m:
            return m.group(0)
    return None


def re_mark(sentence: str, head: str, tail: str) -> str | None:
    """Wrap head/tail with [E1]/[E2] markers for the RE model."""
    hi, ti = sentence.find(head), sentence.find(tail)
    if hi < 0 or ti < 0:
        return None
    marked = sentence
    for start, length, tag in sorted([(hi, len(head), "E1"), (ti, len(tail), "E2")], reverse=True):
        marked = marked[:start] + f"[{tag}] " + marked[start:start + length] + f" [/{tag}]" + marked[start + length:]
    return marked


def extract_relations(sentence, entities, event_type, re_fn=None,
                      schema: dict = EVENT_SCHEMA, min_model_score: float = 0.6) -> list[dict]:
    """Rules first (high precision); the RE model confirms/overrides when confident.

    ``re_fn(sentence, head, tail) -> {"relation", "score"} | None`` is injected by
    the driver (None → rule-only)."""
    trigger = find_trigger(sentence, event_type, schema) if event_type else None
    relations: list[dict] = []
    if not trigger:
        return relations
    for ent in entities:
        rule_rel = TYPE2REL.get(ent["type"])
        model_out = re_fn(sentence, trigger, ent["text"]) if re_fn else None
        if model_out and model_out["relation"] != "NO_RELATION" and model_out["score"] >= min_model_score:
            relations.append({"head": trigger, "relation": model_out["relation"],
                              "tail": ent["text"], "score": model_out["score"], "by": "model"})
        elif rule_rel:
            relations.append({"head": trigger, "relation": rule_rel,
                              "tail": ent["text"], "score": 0.55, "by": "rule"})
    return relations


def kg_validate(relations: list[dict], known_entities) -> list[dict]:
    """Boost a relation's score if its tail is in the KG. Matches BOTH the raw
    surface AND the canonical form (the KG may store either script)."""
    if not known_entities:
        return relations
    for r in relations:
        cand = {r["tail"], canon_entity(r["tail"], REL2TYPE.get(r["relation"], ""))}
        if cand & known_entities:
            r["score"] = round(min(1.0, r["score"] + 0.15), 4)
            r["kg_validated"] = True
    return relations
