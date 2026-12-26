# 19: Manuscript context transfer (v0.4)

Read this with `research_reports/preprint_v0.3/19_MANUSCRIPT_CONTEXT_TRANSFER.md`; where they conflict, **this file wins**. Every number carries a source artifact and an evidence status: RECOMPUTED (re-derived from raw files or predictions here), RECORDED (read from a package report), PROVISIONAL (unvalidated scorer or silver reference), PENDING (needs GPU/humans), BLOCKED. Paths are under `research_reports/preprint_v0.4/` unless stated.

## 1. What changed since manuscript v0.3
1. **Joint article-level split exists** (relevance, event type, news evidence): cross-task contaminated articles 2,366 -> 0 of 11,240 (RECOMPUTED, `joint_split_audit.json`, independent read of the written files). 10,837 groups, largest 13 articles; split 80.01/10.00/9.99%. Evidence rows dropped by the sentence filter: 44 (v3: 4,012). One shared-sentence component of public evidence (4,022 documents = 29.84%; 18,907 rows = 30.64% of independently assigned public rows) is kept wholly in train (owner decision), so public-source valid/test are less redundant than training.
2. **Holdouts H1/H2/H3** built with CPU baselines only (below). XLM-R on joint split and holdouts: PENDING.
3. **FP32 vs INT8 measured for all five models** (below).
4. **NER and RE XLM-R retraining finished on Colab (v3 splits)** - values below are from the notebook output; PENDING verification of hashes/hardware/runtime/seed from the share files.
5. NER revision conflict resolved; licences read from Hub cards.

## 2. Results

### 2.1 Published models, original test sets, FP32 vs dynamic INT8 (RECOMPUTED; `fp32_vs_int8/summary.json`)
| Task | Metric | FP32 | INT8 | Delta | Test rows | Historical |
|---|---|---|---|---|---|---|
| Relevance | F1 | 0.9166 | 0.9149 | -0.0017 | 1,124 (full) | 0.9166 |
| Event type | macro-F1 | 0.8841 | 0.8773 | -0.0068 | 1,119 (full) | 0.8841 |
| Evidence | pooled F1 | 0.6781 | 0.6697 | -0.0084 | 3,000 (seeded subsample) | 0.6865 (full) |
| NER | entity F1 | 0.8295 | 0.8134 | -0.0161 | 1,500 sentences (subsample) | 0.8407 (full) |
| RE | accuracy / macro-F1 (present classes) | 0.9377 / 0.9195 | 0.9293 / 0.8966 | -0.0084 / -0.0229 | 3,000 pairs (subsample) | macro 0.7820 (all labels; not comparable) |
Caveats: subsample differences < ~0.01 are not distinguishable from sampling noise; no CIs; original (leaky) test sets; thresholds fixed from published manifests; historical INT8 numbers (0.9155/0.8796) came from a lineage-B rescoring and are superseded for the preprint by these.
Latency (`fp32_vs_int8/latency_cpu_4threads.csv`; 128 tokens, tokenisation excluded, 5 warm-up, 30 reps, 4 threads, ORT 1.29 vs PyTorch 2.16 eager, shared 4-vCPU Xeon 2.3 GHz): INT8 about 19 ms vs FP32 about 54 ms at batch 1 (2.8x); about 105 ms vs 300-340 ms at batch 8 (2.9-3.2x); INT8 file ~279 MB vs ~1.1 GB FP32. Outlier rows were re-measured; residual variation up to ~2x on this VM, so say "about 3x".

### 2.2 Leakage-controlled XLM-R retraining on v3 splits (Colab L4; notebook output; PENDING verification)
| Task | Metric | Value | CI | n | Historical (different split) |
|---|---|---|---|---|---|
| NER | entity F1 | 0.8097 (P 0.7985, R 0.8212) | [0.8023, 0.8169] | 10,918 sentences (15,619 gold entities) | 0.8407 |
| RE | accuracy | 0.9393 | [0.9335, 0.9450] | 12,371 pairs | n/a |
| RE | macro-F1, supported classes | 0.7705 | [0.7531, 0.9134] | 14 supported classes of 19 | 0.7820 |
Training: 2 epochs each; NER best checkpoint at epoch 2 (validation F1 0.810; train_runtime 530 s); RE best checkpoint at epoch 2 (validation macro-F1 0.7783; train_runtime 1,435 s). The v3 test composition differs (NER test ~97.5% English with 278 Bengali sentences, 16 news; 5 RE classes unsupported), so the change from the historical numbers is **not** a causal estimate of leakage removal. RE's wide macro-F1 CI reflects rare classes. Per-language/source/class tables: in `analysis.json` of the share files (PENDING).

### 2.3 CPU baselines on the joint split and holdouts (RECOMPUTED; `holdout_baselines.csv`; thresholds from validation only; grouped-bootstrap 95% CI, 1,000 draws, seed 13)
| Design | train/valid/test | Test relevant rate | Rule: relevance F1 | TF-IDF+LR: relevance F1 | Rule: event macro-F1 | TF-IDF+LR: event macro-F1 |
|---|---|---|---|---|---|---|
| Joint random | 8,993 / 1,124 / 1,123 | 0.665 | 0.818 [0.796, 0.835] | 0.905 [0.888, 0.920] | 0.755 [0.727, 0.782] | 0.857 [0.836, 0.877] |
| H1 source (bdnews24 = test) | 6,878 / 860 / 3,495 | 0.827 | 0.902 [0.894, 0.909] | 0.932 [0.925, 0.938] | 0.839 [0.827, 0.851] | 0.853 [0.841, 0.863] |
| H2 English sources = test | 7,693 / 961 / 2,585 | 0.274 | 0.521 [0.496, 0.544] | 0.431 [0.407, 0.453] | 0.448 [0.421, 0.474] | 0.000 (Bengali-only vocabulary; reflects vocabulary disjointness) |
| H3 temporal (>= 2020 = test) | 6,839 / 855 / 3,364 | 0.456 | 0.696 [0.680, 0.712] | 0.701 [0.678, 0.722] | 0.637 [0.618, 0.656] | 0.684 [0.659, 0.707] |
H2 unknown-source sensitivity (`h2_known_source_sensitivity.csv`): TF-IDF relevance F1 0.431 all / 0.403 known-source only (n=2,299) / 0.622 unknown-source only (n=286). H2 is language-held-out, **not** a pure source-independent test. H3 confounds era, language and source (almost all pre-2020 articles are Bengali, all post-2020 English); the only same-source temporal contrast (bdpratidin 2020 vs 2017-2019) gives TF-IDF relevance F1 0.878 [0.861, 0.894]. Prevalence shifts (H3 train 76% relevant vs 46% test) also affect F1.

### 2.4 Unchanged from v0.3 (see the v0.3 context file): leak-filtered evidence diagnostics, CPU proxy NER/RE (0.602 -> 0.508; 0.872 -> 0.806), end-to-end protocols (P0 .132/.032/.016; P2 provisional .311/.218/.136, event recall .729), 14 scorer defects, Gold-300 selection (45 + 225 of 300).

## 3. Recommended manuscript claims
- "We found measurable duplicate/shared-sentence overlap in the original NER, RE, evidence, relevance and event-type test sets and built grouped splits with zero observed overlap for the specified keys."
- "A joint article-level split removes observed cross-task article overlap among relevance, event-type and evidence data (2,366 -> 0 articles); NER/RE cannot be linked (no article ids)."
- "XLM-R retrained on the revised NER/RE splits obtains entity F1 0.81 (95% CI 0.80-0.82) and RE accuracy 0.94 / supported-class macro-F1 0.77 against silver and public-benchmark references; these are not directly comparable with the historical values because test composition changed." (after verifying the share files)
- "Dynamic INT8 quantisation reduces CPU latency about 3x relative to FP32 at a cost of 0.2-2.3 points on the headline metrics (original test sets, subsamples for three tasks)."
- "Source, language and temporal shifts cause large drops for simple baselines; H2/H3 are confounded designs."
## 4. Claims that must NOT be made
Human-validated accuracy, generalisation to unseen outlets, leakage-free evaluation, state-of-the-art, superiority of target conditioning, that retraining on joint/holdout splits has been done, that the end-to-end scorer is validated, that NER/RE are cross-task clean, any claim from the pre-verification Colab numbers beyond "reported in the run log", or any statement that INT8 is lossless.

## 5. Remaining work
`17_REMAINING_BLOCKERS.md`; GPU order in `GPU_EXECUTION_SEQUENCE_v0.4.md`. Human tasks: evaluator review (100 cases, two reviewers), Gold-300 decisions and annotation, Bengali NER gold annotation.

## 6. Artifact index
`OWNER_DECISIONS_APPROVED_v0.4.md`, `JOINT_SPLIT_INTEGRITY.md`, `HOLDOUT_EXPERIMENTS.md`, `FP32_VS_INT8_REPORT.md`, `REVISION_AND_LICENCE_RECONCILIATION.md`, `CLAIM_EVIDENCE_MATRIX.md/.csv`, `model_cards/`, `evaluator_review/`, `bn_ner_gold/`, `GOLD300_DECISIONS_FOR_APPROVAL.md/.json`, `notebooks/`, `manifests/`, `16_REPRODUCIBILITY_AND_TEST_REPORT.md`, `18_ARTIFACT_MANIFEST.json`.
