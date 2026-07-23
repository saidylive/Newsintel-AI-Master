"""End-to-end processing pipelines.

    full_pipeline.py         orchestrates every stage and emits funnel metrics
    extraction_pipeline.py   assembles the structured event JSON from model output

Stage order:

    ingestion → cleaning/dedup → event detection → event-type classification
    → evidence selection → NER → relation extraction → knowledge graph
    → search / analytics / RAG

See docs/architecture/ml-pipeline.md.
"""
