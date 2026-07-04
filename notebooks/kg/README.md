# notebooks/kg — NER, Relation Extraction & Knowledge Graph

Two tracks live here:

## Distillation track (the production path) — notebooks 01–07

LLM used **only** to generate training data; production inference is
fine-tuned XLM-R on CPU/MPS. Run in order:

| # | Notebook | What it does | Cost |
|---|----------|--------------|------|
| 01 | `01_generate_ner_dataset` | Teacher-LLM labels ~3k evidence sentences → BIO dataset | $0 (Ollama) / ~$1.5 (Groq) |
| 02 | `02_train_ner_xlmr` | Fine-tune XLM-R token classifier (13 entity types) | ~20–40 min on M-series |
| 03 | `03_ner_inference` | NER on WHOLE articles + visualization + JSON | model-only |
| 04 | `04_generate_relation_dataset` | Teacher labels relations between entity pairs (+negatives) | $0 (Ollama) |
| 05 | `05_train_relation_model` | XLM-R sequence classifier w/ entity markers (16 labels) | ~30–60 min |
| 06 | `06_relation_inference` | article → NER → pairs → RE → triples JSON | model-only |
| 07 | `07_build_knowledge_graph` | normalize entities, load Neo4j via MERGE, stats | free |

Artifacts:
- datasets → `data/kg/ner_dataset/`, `data/kg/re_dataset/`
- models → `data/distill/xlmr/ner/`, `data/distill/xlmr/relation/`
- predictions/triples → `data/kg/ner_predictions/`, `data/kg/triples/`
- shared helpers (tested) → `newsintel_staging/kg/`
  (`ner_schema`, `bio`, `re_schema`, `datagen`)

Every teacher call is cached in `data/llm_calls/llm_calls.jsonl` — re-running
a dataset notebook re-uses previous annotations for free.

## Direct-LLM track (earlier experiment)

- `01_assemble_ner_input` / `02_ner_re_extract` — one LLM call per incident
  (no student model). Superseded by the distillation track for production,
  kept for comparison; its bundle assembly feeds nothing downstream anymore.

## Neo4j quick start

```bash
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
    -e NEO4J_AUTH=neo4j/newsintel123 neo4j:5
```
