"""Deterministic, versioned, leakage-controlled splits ("v3") for the five NewsIntel datasets.

Modules: grouping (duplicate / near-duplicate / link groups), assign (group-aware stratified
assignment), split_ner / split_re / split_evidence / split_articles (dataset policies),
manifest (ids + hashes only, no text), materialize (rebuild split files from originals + manifest),
``python -m ml.data_splits`` (CLI).  See ``research_reports/preprint_v0.3/_agent_notes/splits.md``.
"""
SPLIT_VERSION = "v3"
