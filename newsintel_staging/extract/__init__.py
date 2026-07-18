"""newsintel_staging.extract — distilled-model event-extraction library.

The deterministic glue shared by the Colab orchestrator notebook and (future)
the serving backend: sentence splitting, NER assembly, relation marking, KG
validation, Bengali number rules, and surface normalisation (locations,
vehicles, dates). Stdlib-only — the NER/RE model calls are **injected** by the
driver, so this package carries no torch/pandas/numpy dependency.

Typical use::

    from newsintel_staging.extract import EventExtractor
    ex = EventExtractor(ner_fn=my_ner, re_fn=my_re,
                        known_entities=kg_set, classifier_type=type_map)
    event = ex.extract(article_text, article_id="a1", published_at="2024-07-02")
"""
from __future__ import annotations

from .entities import (EVENT_SCHEMA, REL2TYPE, TYPE2REL, WEAK_DICTS,
                       assemble_entities, detect_event_type, extract_relations,
                       find_trigger, is_fragment, kg_validate, merge_adjacent,
                       ner_dictionary, re_mark, split_sentences, strip_punct_span)
from .extractor import EventExtractor
from .normalize import (VEHICLE_BASES, canon_entity, canon_location,
                        canon_vehicle, gazetteer_status, is_foreign_location,
                        is_timeofday, norm, parse_pub_dt, reset_gazetteer,
                        resolve_date)
from .rules import RULES, apply_rules, parse_number

__all__ = [
    "EventExtractor",
    # entities / schema
    "EVENT_SCHEMA", "TYPE2REL", "REL2TYPE", "WEAK_DICTS", "split_sentences",
    "assemble_entities", "merge_adjacent", "strip_punct_span", "is_fragment",
    "ner_dictionary", "re_mark", "extract_relations", "kg_validate",
    "detect_event_type", "find_trigger",
    # normalize
    "norm", "canon_location", "canon_vehicle", "canon_entity", "is_foreign_location",
    "VEHICLE_BASES", "resolve_date", "is_timeofday", "parse_pub_dt",
    "gazetteer_status", "reset_gazetteer",
    # rules
    "apply_rules", "parse_number", "RULES",
]
