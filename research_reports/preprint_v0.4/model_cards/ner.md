---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [bn, en]
tags: [newsintel, information-extraction, bangla, weak-supervision]
---
# NewsIntel ner (DRAFT card, v0.4 evidence package)

**Hub repo:** `saidylive/newsintel-ner` · **Published revision:** `c2d3e275106dc (registry/Hub main; the Drive manifest string cb9d7a923e269 does not exist on the Hub)` · **Status:** DRAFT; do not publish without the owner's approval.

## Task
Token classification: 11 entity types, 23 BIO tags (Bengali and English).

- **Input:** tokenised sentence (max 256 tokens), first-subword labelling
- **Output:** BIO tags -> character-offset entities
- **Training data:** WikiANN (licence 'unknown' on its card) + in-domain silver + dictionary rules; MultiCoNER was downloaded but is absent from the recovered test composition.
- **Training configuration (published):** xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max length 256, seed 13 (published).
- **Base checkpoint:** `xlm-roberta-base` (revision not pinned in the original training run; PENDING).

## Metrics (reference-label agreement, original split)
- Historical: entity exact-span F1 0.8407 (n=6,267 original test).
- Quantised: see benchmark below.
- Provenance of reference labels: LLM-teacher silver / public benchmark / rules; **not** human gold.

## Split audit (leakage)
17.44% of original test sentences duplicate training sentences; sample F1 0.953 on duplicated vs 0.813 on non-duplicated sentences; WikiANN partitions had been pooled and reshuffled (25,633 violations).

## Leakage-controlled retraining
PENDING: retraining on the leakage-controlled split (see packages) has not produced results.

## FP32 (PyTorch) vs INT8 (ONNX Runtime dynamic quantisation), original test set
| backend | metric | value | n |
|---|---|---|---|
| fp32 | entity_f1 | 0.8295 | 1500 |
| int8 | entity_f1 | 0.8134 | 1500 |
Seeded random subsample of 1500 test rows (seed 13), identical for both backends; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).

## Limitations and intended use
- All training labels are LLM-teacher silver labels, public-benchmark labels or rule-derived labels; **no independent human-annotated NewsIntel gold benchmark exists yet**. Reported scores measure agreement with the reference labels, not accuracy on real news.
- Historical metrics below were computed on the original published split, which has measured train-test overlap (see 'Split audit'). They are retained for traceability, not as a claim of generalisation.
- Bengali-dominant corpus (about 98.5% Bangla rows) with a handful of source outlets; performance on other outlets, other Bengali varieties or other time periods is unmeasured.
- Weights are released for non-commercial research (cc-by-nc-4.0). Source and public-dataset terms are listed in the licence table of the evidence package.
- Not an authoritative record of incidents or people; human verification is required before any consequential use.

## Evidence
Every number above is traceable to the validation packages (v0.2/v0.3/v0.4); statuses VERIFIED / RECOMPUTED / HISTORICAL / PENDING are defined in `19_MANUSCRIPT_CONTEXT_TRANSFER.md`.
