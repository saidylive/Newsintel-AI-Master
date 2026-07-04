"""Knowledge-graph extraction layer (stage 14).

NER + relation extraction over the 13_promotion_payload incidents,
producing entity/relation frames ready for the Neo4j loader.

Decoupled like the rest of ``newsintel_staging`` — no backend imports.
"""
