---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [bn, en]
tags: [newsintel, information-extraction, bangla, weak-supervision]
---
# NewsIntel relevance (DRAFT card, v0.4 evidence package)

**Hub repo:** `saidylive/newsintel-relevance` · **Published revision:** `c549c9b441a7c` · **Status:** DRAFT; do not publish without the owner's approval.

## Task
Binary article relevance gate (relevant public-safety event vs not).

- **Input:** title + lead text (max 256 tokens)
- **Output:** relevance probability; decision at threshold 0.098166 (highest validation threshold with recall >= 0.97)
- **Training data:** Pass-1 teacher decisions (11,240 articles) + assumed-negative random corpus articles; 80/10/10 stratified split, seed 13.
- **Training configuration (published):** xlm-roberta-base, 3 epochs, batch 16, lr 2e-5, fp16, seed 13 (from published manifest); class-weighted CE.
- **Base checkpoint:** `xlm-roberta-base` (revision not pinned in the original training run; PENDING).

## Metrics (reference-label agreement, original split)
- Historical: F1 0.9166 (P/R in manifest), ROC-AUC in manifest; original test n=1,124.
- Quantised: INT8 F1 0.9155 (recorded), see benchmark below.
- Provenance of reference labels: LLM-teacher silver / public benchmark / rules; **not** human gold.

## Split audit (leakage)
Original test: 9-10 cross-split near-duplicate pairs (0.5%); worst/best-case bound on F1 [0.9139, 0.9314]. Joint split removes cross-task article overlap (0 contaminated articles vs 2,366 in v3).

## Leakage-controlled retraining
PENDING: retraining on the leakage-controlled split (see packages) has not produced results.

## FP32 (PyTorch) vs INT8 (ONNX Runtime dynamic quantisation), original test set
| backend | metric | value | n |
|---|---|---|---|
| fp32 | f1 | 0.9166 | 1124 |
| int8 | f1 | 0.9149 | 1124 |
Full original test set; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).

## Limitations and intended use
- All training labels are LLM-teacher silver labels, public-benchmark labels or rule-derived labels; **no independent human-annotated NewsIntel gold benchmark exists yet**. Reported scores measure agreement with the reference labels, not accuracy on real news.
- Historical metrics below were computed on the original published split, which has measured train-test overlap (see 'Split audit'). They are retained for traceability, not as a claim of generalisation.
- Bengali-dominant corpus (about 98.5% Bangla rows) with a handful of source outlets; performance on other outlets, other Bengali varieties or other time periods is unmeasured.
- Weights are released for non-commercial research (cc-by-nc-4.0). Source and public-dataset terms are listed in the licence table of the evidence package.
- Not an authoritative record of incidents or people; human verification is required before any consequential use.

## Evidence
Every number above is traceable to the validation packages (v0.2/v0.3/v0.4); statuses VERIFIED / RECOMPUTED / HISTORICAL / PENDING are defined in `19_MANUSCRIPT_CONTEXT_TRANSFER.md`.
