# Taxonomy & Event Extraction Pipeline

Notebooks in this directory implement the full pipeline from raw merged articles to structured event JSON.

## Pipeline

```
Raw Articles (756k)
        ↓
01  Cleaning + Deduplication        →  clean_articles.parquet
        ↓
02  Embedding Store                 →  embeddings/ (FAISS / ChromaDB)
        ↓
03  Topic Discovery                 →  topic_clusters.parquet
        ↓
04  Human Taxonomy Review           →  taxonomy_map.json
        ↓
05  Labeled Dataset                 →  labeled_articles.parquet
        ↓
06  Event Classifier                →  event_scores.parquet
        ↓
07  Event Type Classifier           →  event_type_scores.parquet
        ↓
08  Sentence Evidence Classifier    →  evidence_sentences.parquet
        ↓
09  Numeric Relevance Detector      →  numeric_flag.parquet
        ↓
10  NER / Extraction Model          →  ner_spans.parquet
        ↓
11  Structured Event JSON           →  structured_events.jsonl
```

## Input

`/kaggle/working/filtered_articles.parquet` — produced by `notebooks/staging/01c_merge_kaggle_sources.ipynb`

## Notebooks

| # | Notebook | Purpose |
|---|----------|---------|
| 01 | `01_clean_dedup.ipynb` | Remove near-duplicates, normalise text |
| 02 | `02_embedding_store.ipynb` | Multilingual sentence embeddings → vector index |
| 03 | `03_topic_discovery.ipynb` | HDBSCAN / k-means cluster discovery |
| 04 | `04_taxonomy_review.ipynb` | Map cluster IDs → human-reviewed event labels |
| 05 | `05_labeled_dataset.ipynb` | Build silver-labeled training corpus |
| 06 | `06_event_classifier.ipynb` | Binary: is this article an event? |
| 07 | `07_event_type_classifier.ipynb` | Multi-class: flood / election / crime / … |
| 08 | `08_sentence_evidence.ipynb` | Sentence-level evidence span detection |
| 09 | `09_numeric_relevance.ipynb` | Flag articles with extractable quantities |
| 10 | `10_ner_extraction.ipynb` | NER spans + LLM-assisted slot filling |
| 11 | `11_structured_event_json.ipynb` | Assemble final structured event records |
