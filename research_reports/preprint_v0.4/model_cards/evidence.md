---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [bn, en]
tags: [newsintel, information-extraction, bangla, weak-supervision]
---
# NewsIntel evidence (DRAFT card, v0.4 evidence package)

**Hub repo:** `saidylive/newsintel-evidence` · **Published revision:** `c749dd7cf2726` · **Status:** DRAFT; do not publish without the owner's approval.

## Task
Target-conditioned evidence sentence selection: (target description, candidate sentence) -> supports / not.

- **Input:** text pair: 'type: .. | target: .. | need: .. | event: ..' + sentence (max 192 tokens)
- **Output:** evidence score; pooled threshold 0.5; ranking by score within (document, target)
- **Training data:** Silver cited spans + FEVER (CC-BY-SA-3.0/GPL-3.0), HotpotQA (CC-BY-SA-4.0), Re-DocRED (MIT) auxiliary data; document-level split.
- **Training configuration (published):** xlm-roberta-base, 5 epochs, batch 256, lr 5e-5, bf16, max length 192, early stopping patience 2, inverse-source-frequency sampling.
- **Base checkpoint:** `xlm-roberta-base` (revision not pinned in the original training run; PENDING).

## Metrics (reference-label agreement, original split)
- Historical: pooled F1 0.6865 (n=13,469); NewsIntel in-domain F1 0.5961 (n=7,555).
- Quantised: see benchmark below.
- Provenance of reference labels: LLM-teacher silver / public benchmark / rules; **not** human gold.

## Split audit (leakage)
Zero document-id overlap but repeated sentences across documents; leak-filtered pooled F1 0.6601 (n=11,571), news-domain 0.5974 (n=7,479). 564 v3-evidence-test news documents are relevance-train articles (fixed in the joint split).

## Leakage-controlled retraining
PENDING: retraining on the leakage-controlled split (see packages) has not produced results.

## FP32 (PyTorch) vs INT8 (ONNX Runtime dynamic quantisation), original test set
| backend | metric | value | n |
|---|---|---|---|
| fp32 | f1 | 0.6781 | 3000 |
| int8 | f1 | 0.6697 | 3000 |
Seeded random subsample of 3000 test rows (seed 13), identical for both backends; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).

## Limitations and intended use
- All training labels are LLM-teacher silver labels, public-benchmark labels or rule-derived labels; **no independent human-annotated NewsIntel gold benchmark exists yet**. Reported scores measure agreement with the reference labels, not accuracy on real news.
- Historical metrics below were computed on the original published split, which has measured train-test overlap (see 'Split audit'). They are retained for traceability, not as a claim of generalisation.
- Bengali-dominant corpus (about 98.5% Bangla rows) with a handful of source outlets; performance on other outlets, other Bengali varieties or other time periods is unmeasured.
- Weights are released for non-commercial research (cc-by-nc-4.0). Source and public-dataset terms are listed in the licence table of the evidence package.
- Not an authoritative record of incidents or people; human verification is required before any consequential use.

## Evidence
Every number above is traceable to the validation packages (v0.2/v0.3/v0.4); statuses VERIFIED / RECOMPUTED / HISTORICAL / PENDING are defined in `19_MANUSCRIPT_CONTEXT_TRANSFER.md`.
