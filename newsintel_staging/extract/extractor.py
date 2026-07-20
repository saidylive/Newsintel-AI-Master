"""EventExtractor — the deterministic assembly that turns an article into a
structured event record, given injected NER/RE model callables.

The library owns the *logic*; the driver owns the *models*. A notebook injects
cache-backed batched model functions; a CPU backend injects ONNX-backed ones.
Same code path, one place to test.
"""
from __future__ import annotations

import re
from statistics import mean

from . import entities as _E
from .normalize import (canon_entity, canon_location, is_foreign_location,
                        is_timeofday, norm, parse_pub_dt, resolve_date)
from .rules import apply_rules, parse_number

_BN_CHAR = re.compile(r"[ঀ-৿]")

# Attributes that must hold a NUMBER, never an entity surface.
COUNT_ATTRS = frozenset({"deaths", "injuries", "affected", "damaged"})


def _uniq(seq) -> list[str]:
    return sorted({s for s in seq if s})


class EventExtractor:
    """Assemble a structured event from an article. Inject the model callables:

    * ``ner_fn(sentence) -> list[entity dict]`` — required for real entities;
      each dict has ``text/type/start/end/score`` (raw HF token-classification
      output shape, already assembled). If None, dictionary NER only.
    * ``re_fn(sentence, head, tail) -> {"relation","score"} | None`` — optional;
      None means rule-based relations only.
    * ``known_entities`` — set for KG validation (empty → no boost).
    * ``classifier_type`` — {article_id: event_type} from a trained event-type
      model; overrides the trigger-word heuristic when present.
    """

    def __init__(self, *, ner_fn=None, re_fn=None, known_entities=frozenset(),
                 classifier_type=None, schema: dict = _E.EVENT_SCHEMA):
        self.ner_fn = ner_fn
        self.re_fn = re_fn
        self.known_entities = set(known_entities or ())
        # Held by REFERENCE, not copied: the driver may seed it after
        # construction (e.g. once the event-type parquet is joined). Pass the
        # same dict object and mutate it in place.
        self.classifier_type = classifier_type if classifier_type is not None else {}
        self.schema = schema

    # -- event typing ------------------------------------------------------- #
    def _event_type(self, text, article_id):
        if article_id in self.classifier_type:
            return self.classifier_type[article_id], 1
        return _E.detect_event_type(text, self.schema)

    def _ner(self, sentence):
        return self.ner_fn(sentence) if self.ner_fn else _E.assemble_entities(sentence, [])

    # -- main --------------------------------------------------------------- #
    def extract(self, article, article_id="", source="", published_at="") -> dict:
        text = norm(article)
        sentences = _E.split_sentences(text)
        event_type, trigger_hits = self._event_type(text, article_id)

        all_entities, all_relations, evidence, attributes = [], [], [], {}
        for sent in sentences:
            ents = self._ner(sent)
            if not ents:
                continue
            rels = _E.kg_validate(
                _E.extract_relations(sent, ents, event_type, self.re_fn, self.schema),
                self.known_entities)
            rules = apply_rules(sent)
            if ents or rels or rules:
                evidence.append(sent)
            all_entities += [{**e, "sentence": sent} for e in ents]
            all_relations += rels
            for k, v in rules.items():
                attributes.setdefault(k, v)

        # config-driven attributes from relations, canonicalised + deduped
        if event_type:
            for attr, rel_name in self.schema[event_type]["attributes"].items():
                if attr in COUNT_ATTRS and attr in attributes:
                    continue                      # regex already gave a number
                etype_of_tail = _E.REL2TYPE.get(rel_name, "")
                vals = sorted({canon_entity(r["tail"], etype_of_tail)
                               for r in all_relations if r["relation"] == rel_name} - {""})
                if not vals or attr in attributes:
                    continue
                if attr in COUNT_ATTRS:
                    # A count must be a NUMBER. The RE model can tag a non-numeric
                    # entity with HAS_DEATH_COUNT (e.g. "arrested"), which would
                    # otherwise land a string in deaths/injuries.
                    nums = [n for n in (parse_number(v) for v in vals) if n is not None]
                    if nums:
                        attributes[attr] = nums[0] if len(nums) == 1 else nums
                    continue
                attributes[attr] = vals[0] if len(vals) == 1 else vals

        lang = "bn" if _BN_CHAR.search(text) else "en"

        # locations: canonical (analysable) + raw surfaces (traceable) + scope
        loc_raw = [e["text"] for e in all_entities if e["type"] == "LOCATION"]
        loc_canon = _uniq(canon_location(t) for t in loc_raw)
        foreign_locs = [l for l in loc_canon if is_foreign_location(l)]
        bd_locs = [l for l in loc_canon if not is_foreign_location(l)]
        is_foreign = bool(foreign_locs) and not bd_locs

        # dates: real relative-date mentions vs times-of-day; resolve the former
        date_raw = [e["text"] for e in all_entities if e["type"] == "DATE"]
        pub = parse_pub_dt(published_at)
        date_mentions = [d for d in date_raw if not is_timeofday(d)]
        resolved = _uniq(r for r in (resolve_date(d, pub) for d in date_mentions) if r)

        # confidence — heuristic, UNCALIBRATED (no labelled eval set yet)
        ner_conf = float(mean([e["score"] for e in all_entities])) if all_entities else 0.0
        re_conf = float(mean([r["score"] for r in all_relations])) if all_relations else 0.0
        want = self.schema[event_type]["attributes"] if event_type else {}
        attr_cov = len([k for k in attributes if k in want]) / len(want) if want else 0.0
        confidence = round(0.6 * re_conf + 0.4 * attr_cov, 3)

        # relations with canonical tail (+ raw for traceability)
        rels_out = [{**r, "tail": canon_entity(r["tail"], _E.REL2TYPE.get(r["relation"], "")),
                     "tail_raw": r["tail"]} for r in all_relations]

        return {
            "event_id": f"evt_{abs(hash(text)) % 10**10}", "article_id": article_id,
            "domain": "public_safety", "event_type": event_type or "unknown",
            "title": sentences[0][:120] if sentences else "",
            "summary": " ".join(evidence[:2])[:400], "language": lang, "source": source,
            "published_at": published_at,
            "locations": loc_canon,
            "location_mentions": _uniq(loc_raw),
            "foreign_locations": foreign_locs,
            "is_foreign": is_foreign,
            "persons": _uniq(canon_entity(e["text"], "PERSON") for e in all_entities if e["type"] == "PERSON"),
            "organizations": _uniq(canon_entity(e["text"], "ORG") for e in all_entities if e["type"] == "ORG"),
            "date_mentions": _uniq(date_mentions),
            "dates_resolved": resolved,
            "time_mentions": _uniq(d for d in date_raw if is_timeofday(d)),
            "entities": [{k: e[k] for k in ("text", "type", "score")} for e in all_entities],
            "relations": rels_out, "attributes": attributes,
            "evidence_sentences": evidence[:5],
            "confidence": confidence,
            "confidence_components": {"ner": round(ner_conf, 3), "re": round(re_conf, 3),
                                      "attr_coverage": round(attr_cov, 3),
                                      "n_signals": len(all_relations) + len(attributes)},
        }
