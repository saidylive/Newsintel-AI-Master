---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [bn, en]
tags: [newsintel, information-extraction, bangla, weak-supervision]
---
# NewsIntel re (DRAFT card, v0.4 evidence package)

**Hub repo:** `saidylive/newsintel-re` · **Published revision:** `c3350e03a50db` · **Status:** DRAFT; do not publish without the owner's approval.

## Task
Relation classification between a marked entity pair in a sentence (19 labels incl. no-relation).

- **Input:** sentence with entity markers (max 256 tokens)
- **Output:** softmax over 19 labels
- **Training data:** Public relation corpora (Re-DocRED MIT, SemEval-2010 Task 8: no licence on its card) + silver fields + sampled negatives.
- **Training configuration (published):** xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max length 256, seed 13 (published).
- **Base checkpoint:** `xlm-roberta-base` (revision not pinned in the original training run; PENDING).

## Metrics (reference-label agreement, original split)
- Historical: macro-F1 0.7820, accuracy in manifest (original test n=12,373).
- Quantised: see benchmark below.
- Provenance of reference labels: LLM-teacher silver / public benchmark / rules; **not** human gold.

## Split audit (leakage)
97.12% of original test pairs share a sentence with training; 17.4% repeat the sentence/head/tail tuple; the historical score is not a sentence-independent evaluation. Five of 19 relations have no test support after regrouping.

## Leakage-controlled retraining
PENDING: retraining on the leakage-controlled split (see packages) has not produced results.

## FP32 (PyTorch) vs INT8 (ONNX Runtime dynamic quantisation), original test set
| backend | metric | value | n |
|---|---|---|---|
| fp32 | accuracy | 0.9377 | 3000 |
| int8 | accuracy | 0.9293 | 3000 |
Seeded random subsample of 3000 test rows (seed 13), identical for both backends; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).

## Limitations and intended use
- All training labels are LLM-teacher silver labels, public-benchmark labels or rule-derived labels; **no independent human-annotated NewsIntel gold benchmark exists yet**. Reported scores measure agreement with the reference labels, not accuracy on real news.
- Historical metrics below were computed on the original published split, which has measured train-test overlap (see 'Split audit'). They are retained for traceability, not as a claim of generalisation.
- Bengali-dominant corpus (about 98.5% Bangla rows) with a handful of source outlets; performance on other outlets, other Bengali varieties or other time periods is unmeasured.
- Weights are released for non-commercial research (cc-by-nc-4.0). Source and public-dataset terms are listed in the licence table of the evidence package.
- Not an authoritative record of incidents or people; human verification is required before any consequential use.

## Evidence
Every number above is traceable to the validation packages (v0.2/v0.3/v0.4); statuses VERIFIED / RECOMPUTED / HISTORICAL / PENDING are defined in `19_MANUSCRIPT_CONTEXT_TRANSFER.md`.
