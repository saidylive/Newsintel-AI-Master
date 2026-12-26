# NewsIntel preprint validation v0.4: executive summary

Date: 2026-12-26. Base: repository `saidylive/Newsintel-AI-Master`, branch `preprint-validation-leakage-remediation`; audited code base commit `a34edb4`. This package continues v0.3; it does not replace the manuscript. Evidence vocabulary: RECOMPUTED, RECORDED, PROVISIONAL, PENDING, BLOCKED (see `CLAIM_EVIDENCE_MATRIX.md`).

## What v0.4 adds
1. **Joint article-level split** across relevance, event type and news evidence (`JOINT_SPLIT_INTEGRITY.md`): contaminated articles 2,366 (v3) -> 0 of 11,240, read independently from the materialised files; 10,837 groups; 80.01/10.00/9.99%. Not described as leakage-free: NER/RE are unlinked, incident grouping is heuristic, no temporal control.
2. **Three holdouts** (source H1, language/source H2, temporal H3) with CPU baselines and grouped-bootstrap CIs (`HOLDOUT_EXPERIMENTS.md`, `holdout_baselines.csv`); H2 known-source-only sensitivity (`h2_known_source_sensitivity.csv`). H3 is confounded (era x language x source). XLM-R on holdouts: PENDING (GPU).
3. **FP32 vs INT8 for all five published models** (`FP32_VS_INT8_REPORT.md`): FP32 reproduces published relevance F1 0.9166 and event macro-F1 0.8841 exactly; INT8 costs 0.0017-0.0229 on the headline metrics; INT8 is about 2.8x faster at batch 1 (19 ms vs 54 ms, 128 tokens, 4 vCPU).
4. **Retraining kit for relevance, event type and evidence** on the joint split (+ holdouts) with manifest-matched hyper-parameters (3 ep, batch 16, lr 2e-5); notebook status PENDING; 19 synthetic tests pass.
5. **Colab NER/RE retraining on the v3 splits has finished.** Notebook output (not yet verified against the share files): NER entity F1 0.8097 (95% CI 0.8023-0.8169, 10,918 test sentences); RE accuracy 0.9393 and macro-F1 over supported classes 0.7705 (CI 0.7531-0.9134, 12,371 pairs). Status: PENDING VERIFICATION until `frozen_config.sha256`, hardware, runtime and seed are read from the share files.
6. **Human-review packages**: two-reviewer evaluator package (100 existing cases, independent order and ids), Gold-300 decision sheet (36 decisions, all awaiting owner approval), Bengali news NER annotation set (300 sentences). Zero judgments/annotations exist.
7. **Provenance fixes**: NER revision conflict resolved (Hub `main` = `c2d3e275106dc`); dataset licences read from Hub cards (`REVISION_AND_LICENCE_RECONCILIATION.md`); revised model cards (`model_cards/`, DRAFT).
8. **Claim-by-claim evidence matrix** for manuscript v0.3 (`CLAIM_EVIDENCE_MATRIX.md`, 52 rows).

## What is still not established
- No independent accuracy: every score is agreement with LLM-teacher silver, public-benchmark or rule labels.
- The end-to-end scorer is not human-validated; P2 is provisional.
- No XLM-R model has been retrained on the joint split or on any holdout.
- Cross-task leakage for NER/RE is undetectable (no article ids).
- Provenance of ~758,000 articles and 3,954 Pass-1 labels; base-model revision; news-source licences.

## Owner decisions applied
`OWNER_DECISIONS_APPROVED_v0.4.md` (five decisions). Open decisions: `GOLD300_DECISIONS_FOR_APPROVAL.md` (36), plus which hold-out designs to run on GPU first (`GPU_EXECUTION_SEQUENCE_v0.4.md`).
