---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [bn, en]
tags: [newsintel, information-extraction, bangla, weak-supervision]
---
# NewsIntel event-type (DRAFT card, v0.4 evidence package)

**Hub repo:** `saidylive/newsintel-event-type` · **Published revision:** `cf651b4757647` · **Status:** DRAFT; do not publish without the owner's approval.

## Task
Multi-label event type: accident, disaster, crime (crop reports are NOT supported by this model).

- **Input:** title + lead text (max 256 tokens)
- **Output:** per-class sigmoid; thresholds accident 0.675, disaster 0.75, crime 0.55
- **Training data:** Pass-1 target types incl. no-event negatives (11,187 rows), seed 13 split.
- **Training configuration (published):** xlm-roberta-base, multi-label BCE, 3 epochs, batch 16, lr 2e-5, seed 13; per-label thresholds tuned on validation.
- **Base checkpoint:** `xlm-roberta-base` (revision not pinned in the original training run; PENDING).

## Metrics (reference-label agreement, original split)
- Historical: macro-F1 0.8841 (test n=1,119).
- Quantised: INT8 macro-F1 0.8796 (recorded), see benchmark below.
- Provenance of reference labels: LLM-teacher silver / public benchmark / rules; **not** human gold.

## Split audit (leakage)
Two near-duplicate rows in original test; the incident-cluster audit was incomplete in v0.2 and is done in v3/joint (60 incident keys spanning partitions in the original split).

## Leakage-controlled retraining
PENDING: retraining on the leakage-controlled split (see packages) has not produced results.

## FP32 (PyTorch) vs INT8 (ONNX Runtime dynamic quantisation), original test set
| backend | metric | value | n |
|---|---|---|---|
| fp32 | macro_f1 | 0.8841 | 1119 |
| int8 | macro_f1 | 0.8773 | 1119 |
Full original test set; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).

## Limitations and intended use
- All training labels are LLM-teacher silver labels, public-benchmark labels or rule-derived labels; **no independent human-annotated NewsIntel gold benchmark exists yet**. Reported scores measure agreement with the reference labels, not accuracy on real news.
- Historical metrics below were computed on the original published split, which has measured train-test overlap (see 'Split audit'). They are retained for traceability, not as a claim of generalisation.
- Bengali-dominant corpus (about 98.5% Bangla rows) with a handful of source outlets; performance on other outlets, other Bengali varieties or other time periods is unmeasured.
- Weights are released for non-commercial research (cc-by-nc-4.0). Source and public-dataset terms are listed in the licence table of the evidence package.
- Not an authoritative record of incidents or people; human verification is required before any consequential use.

## Evidence
Every number above is traceable to the validation packages (v0.2/v0.3/v0.4); statuses VERIFIED / RECOMPUTED / HISTORICAL / PENDING are defined in `19_MANUSCRIPT_CONTEXT_TRANSFER.md`.
