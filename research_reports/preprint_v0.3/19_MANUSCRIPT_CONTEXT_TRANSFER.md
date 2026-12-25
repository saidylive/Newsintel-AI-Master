# 19 — Manuscript context transfer, v0.3 (standalone)

For an AI assistant or co-author completing the NewsIntel AI manuscript **without repository access**. Supersedes the v0.2 transfer document where they conflict; v0.2 facts not repeated here (corpus funnel, teacher mix, INT8 benchmark, lineage-A confirmation) remain valid and are summarised in §2.

**Evidence statuses.** VERIFIED = read from a primary file · RECOMPUTED = calculated from real data in this work · HUMAN-VALIDATED = confirmed by independent human review (**none exist yet**) · HISTORICAL = reported earlier, not re-derived · PROVISIONAL = computed but depends on an unvalidated method · MISSING · PLANNED. Code, tests and generated notebooks are never results. All labels in this project are **LLM-teacher silver**: every metric below is agreement with a teacher ensemble, not accuracy against humans.

## 0. Hard rules for the manuscript
1. **Do not claim** leakage-free evaluation, human-validated end-to-end quality, accuracy on Bangladeshi news, or that leakage removal "reduced" or "improved" NER/RE performance of the published architecture (XLM-R was **not** retrained on v3).
2. **Do not cite** `e2e_v2`'s relaxed headline (0.780 / 0.320 / 0.282 / 0.247) as extraction quality: it contains defects D1–D3 (±1 count tolerance, ambiguous-district acceptance, and a field named `field_exact_match` that is the relaxed value).
3. Report each metric with its split version, test-set composition and confidence interval; say "agreement with silver labels".
4. State the primary end-to-end protocol as P2 (event-aligned strict) **provisional until human review**.

## 1. What was fixed (Phase A) — RECOMPUTED
Source: `04_POST_REMEDIATION_LEAKAGE_AUDIT.json`, `02_SPLIT_STATISTICS_BEFORE_AFTER.csv`, `03_SPLIT_MANIFESTS.json`, `01_LEAKAGE_REMEDIATION_REPORT.md`. Method: `ml.data_splits` (grouping by exact + near-duplicate text [5-word shingles Jaccard ≥ 0.8; trigram for NER], union-find; seed 13) + `ml.evaluation.audit_leakage_v3` on both versions.

| Dataset | Test rows with key also in train: original → v3 | Sizes tr/va/te: original → v3 | Dropped |
|---|---|---|---|
| NER | token-sequence 1,093 (17.44%) → 0; WikiANN partition violations 25,633 → 0 | 50,130/6,266/6,267 → 38,530/10,965/10,918 | 2,233 duplicate copies + 17 conflicting-label rows |
| RE | sentence 12,017 (97.12%) → 0; (sentence, head, tail) 2,153 (17.4%) → 0 | 98,978/12,372/12,373 → 98,978/12,374/12,371 | 0 |
| Evidence | sentence 1,898 (14.09%) → 0 | 108,721/13,619/13,469 → 108,721/11,552/11,524 | 3,992 exact + 20 near-duplicate rows |
| Relevance | near-duplicate rows 6 (0.53%) → 0; incident keys spanning partitions 60 → 0 | 8,992/1,124/1,124 → 8,993/1,123/1,124 | 0 |
| Event type | near-duplicate rows 2 (0.18%) → 0 | 8,949/1,119/1,119 → 8,950/1,118/1,119 | 0 |

Costs: Bengali NER evaluation shrinks to 278 test sentences (262 WikiANN + 16 news); valid/test ≈ 97.5% English; FEVER ≈ absent from valid/test evidence (news-domain reporting only); RE: 5 of 19 relations still without test support (HAS_PRODUCTION_AMOUNT 3/0/0). Corpus-wide: 8 id-suffix groups cross source prefixes but none has identical normalised text; 165 exact-text duplicate groups, none across sources. **Residual risks:** no document ids for RE/NER (head/tail pair overlap 28.7%); weak-dictionary provenance NOT_RUN; cross-task contamination (564 v3 evidence-test documents are relevance-train articles); incident linking heuristic; no temporal/source hold-out; teacher not split-aware.

## 2. Carried over from v0.2 (VERIFIED/RECOMPUTED there; see v0.2 package)
Published bundles = lineage A (seed-13 splits reproduce the published relevance test exactly). Relevance F1 0.9166 (n=1,124), event-type macro-F1 0.8841, evidence pooled F1 0.6865 / news-domain 0.5961, NER 0.8407, RE 0.7820 — all HISTORICAL-verified from Drive files and independently re-scored for relevance/event-type. INT8 graphs: relevance 0.9155, event-type 0.8796; 24–28 ms per 128-token sentence on 4 vCPU. Teacher: ≥ 5 configurations, 35% of Pass-1 labels without logged provenance, teacher event rate bn 78% vs en 27%; $0.364; 26,854 calls.

## 3. Component results before/after (`07_COMPONENT_METRICS_BEFORE_AFTER.csv`, `06_RETRAINING_RESULTS.csv`)

### 3a. XLM-R models (published checkpoints) — independent re-evaluation without retraining (RECOMPUTED)
| Model | Historical | Leak-filtered original test | Source |
|---|---|---|---|
| Relevance F1 | 0.9166 | change ≤ 0.004 (6–7 near-dup rows) / ≤ 0.015 (25 incident-overlap rows); worst/best-case [0.9139, 0.9314] | `filtered_original_eval.json` |
| Event-type macro-F1 | 0.8841 | immaterial (2 near-dup rows) | audit JSON |
| Evidence pooled F1 | 0.6865 | **0.6601** (n=11,571; grouped CI [0.627, 0.769]); leaked rows alone 0.898 | same |
| Evidence news-domain F1 | 0.5961 | **0.5974** (n=7,479); bn 0.5879→0.5893 (n 6,237→6,167); en 0.6415→0.6422 | same |
| NER entity-F1 | 0.8407 | prediction-sample (1,000 sentences) 0.831; duplicates 0.953 (n=167) vs non-duplicates 0.813 (n=833) | `drive_results/ner_duplicate_effect_sample.json` (v0.2) |
| RE macro-F1 | 0.7820 | not re-scorable without predictions (97.12% sentence overlap); **PENDING retrain** | — |

### 3b. NER and RE retraining — **PENDING** (status of the experiment, not a result)
`ml/training/retrain_v3.py` (frozen config + hash, validation-only selection, one locked test evaluation, labels-only predictions, hardware log) and `notebooks/retrain_v3_ner_re_colab.ipynb` are ready; smoke-tested on CPU with a random miniature model (SMOKE_ONLY, no numbers). Hyper-parameters = published (xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max_len 256, seed 13; fp16 on CUDA). Original numbers: NER entity-F1 0.8407 (P 0.8260 R 0.8560); RE macro-F1 0.7820, accuracy 0.9393.

### 3c. CPU proxy experiments (RECOMPUTED; **not XLM-R**; composition also changes)
| Task | Original | v3 | Notes |
|---|---|---|---|
| NER entity-F1 (all test) | 0.602 [0.590, 0.614] | 0.508 [0.498, 0.517] | duplicates 0.902 vs unseen 0.558 on the original test; news-domain 0.642→0.608; Bengali 0.818→0.552 (n 1,248→278); v3 test ≈ 90% WikiANN |
| RE macro-F1 (supported classes) | 0.872 [0.844, 0.886] | 0.806 [0.777, 0.884] | accuracy 0.882→0.872; CIs overlap; unique test sentences 7,733→1,957 |
Source: `ml/evaluation/proxy_leakage.py`, CI = multinomial bootstrap over normalised-sentence groups (1,000 draws, seed 13).

### 3d. Cheap baselines (`14_BASELINE_COMPARISON.csv`; RECOMPUTED; CPU; original = reconstructed lineage-A split vs v3)
Relevance F1: keyword rule 0.821 [0.802, 0.840] → 0.813 [0.794, 0.832]; TF-IDF+LR 0.907 [0.892, 0.922] → 0.911 [0.897, 0.926]. Event-type macro-F1: rule 0.748 → 0.735; TF-IDF+LR 0.849 → 0.830. Evidence (news-domain test): unconditioned classifier F1 0.461 → 0.461; target-conditioned 0.473 → 0.474; **paired conditioned−unconditioned difference 0.013 [−0.003, 0.029] (original) and 0.014 [−0.004, 0.029] (v3): not distinguishable from zero in the news domain**, whereas on the pooled test it is 0.171 → 0.114 (driven by public data). BM25 hit@1 0.952 pooled / 0.998 news-domain (original), 0.958 / 0.997 (v3): lexical retrieval is already very strong for these targets, so evidence "conditioning" and the ranking metric need a harder protocol before claims. Historical lineage-B baselines (MiniLM+LR 0.799/0.862/0.729) are a different split and must not be compared.

## 4. Evaluator validation (Phase B)
**Preserved historical:** P0 original evaluator 0.772 / 0.132 / 0.032 / 0.016 (RECOMPUTED, reproduced exactly; `legacy_scoring`). **Provisional v2 relaxed headline** (0.780 / 0.320 / 0.282 / 0.247): retained as a comparator only.
**Audit of `e2e_v2.py` (`13_EVALUATOR_ABLATION_REPORT.md`, defects D1–D14, each with a synthetic reproducing test):** D1 High — counts accepted within `max(1,10%)` (0~1, 9~10; 64 field + 3 relation pairs on real data); D2 High — shared district names resolved by popularity, first-word fallback, skeleton path returns all units (3,312 relaxed-only location pairs: 1,018 single-word fallback, 517 ambiguous multi-district, 227 skeleton); D3 High (reporting) — `field_exact_match` is the relaxed value (0.320 vs exact 0.310; location 0.247 relaxed vs 0.061 exact); D4 Med-High — alignment uses the values it then scores (circular); D5 location unit = whole reference string and `_dedupe` merges different places of one district; D6 `parse_number` ("17-year-old"→17, "a"→1); D7 categorical relaxed = any shared token ("paddy"→"rice"); D8–D11 units ignored, relation head ignored, crop_report excluded from the type denominator, many-to-one vocabulary; D12 CIs only for 4 numbers; D13 evaluation set has no non-event articles; D14 null vs 0 handled correctly (verified).
**Four protocols (RECOMPUTED, PROVISIONAL; 95% CI bootstrap over articles, 1,000 draws, seed 13; `12_STRICT_RELAXED_EVALUATION.csv`):**
| | P0 original | P1 strict normalised | P2 event-aligned strict | P3 relaxed (corrected rules) |
|---|---|---|---|---|
| Event-type accuracy | 0.772 (0.762–0.782) | 0.772 | 0.772 | 0.772 |
| Event-type macro-F1 (3 classes) | n/a | 0.805 (0.796–0.814) | 0.806 (0.796–0.815) | 0.806 |
| Event-detection recall | n/a | 0.999 (article level) | **0.729** (0.718–0.740) | 0.729 |
| Field match rate (8 headline fields) | 0.132 (0.125–0.140) | 0.417 (0.409–0.425) | **0.311** (0.302–0.320) | 0.316 (0.307–0.325) |
| Relation F1 | 0.032 (0.029–0.035) | 0.268 (0.264–0.273) | **0.218** (0.213–0.223) | 0.231 (0.226–0.236) |
| Location F1 | 0.016 (0.014–0.019) | 0.164 (0.159–0.169) | **0.136** (0.131–0.141) | 0.155 (0.150–0.159) |
Event recall is capped at 0.729 because the predictor emits one event per article (7,012 of 9,617 silver events); detection precision is 1.000 by construction (no non-event articles). crop_report reported separately (precision 0.441, recall 0.638). **Primary protocol: P2**, chosen for defensibility (no tolerance, event-level units, alignment not using scored values) and **not** for its score; P3 = sensitivity analysis; P1 = comparison with the historical convention.
**Ablation (RECOMPUTED):** cross-language value normalisation is the only transformation that matters in aggregate (alone +0.327 field match, 13,994 newly accepted matches; leave-one-out → 0.070); Unicode, numeric/unit and gazetteer normalisation each move headlines ≤ 0.01 (but change individual pairs); event alignment lowers scores (field 0.417 → 0.311); corrected relaxed rules add +0.005 field / +0.013 relation / +0.019 location (865 newly accepted matches: R_GEO_DISTRICT 579, R_CAT_SUBSET 143, R_GEO_SKEL 142, R_NUM_REL10 6); the v2-only behaviours add +0.082 location F1 (3,606 matches). 12,475 of 15,032 distinct predicted location segments do not resolve in the bundled gazetteer.
**Human validation: `AWAITING_HUMAN_VALIDATION`.** 100 blinded cases (seed 13, 100 distinct articles, frame 51,923 items, 15 disjoint strata, inclusion probabilities recorded; `08_*`, `09_*`, `10_*`, `review_sampling_summary.json`); the reviewer files (with article context) and the key (evaluator decisions) are **private** and not in the package. Run `python -m ml.evaluation.validate_evaluator` after two independent reviewers have judged the cases; nothing here is a human judgment.

## 5. Gold-300 (Phase D) — PLANNED, infrastructure ready, **no annotations** (`15_GOLD300_PILOT_READINESS.md`)
Selected from the real corpus with training-overlap exclusions (32,728 training/teacher ids, id-suffix links, near-duplicate and exact-sentence checks on candidates), seed 20260101: **45 pilot + 225 test of 300 requested** (accepted×non_target empty; 270 articles in 270 groups; crop_report 10 pilot + 50 test as a separate track); language 222 Bengali / 48 English (17.8%; target 30% not met — the rule-accepted pool has no clean English article). Residual overlap risks: stage-11 incident membership unavailable, near-duplicate checks only on candidates, id-less NER/RE rows, XLM-R pre-training overlap unknowable. Owner decisions D1–D6 and 17 schema decision points open; the academic annotation guidelines are not in the repository. Annotator files and keys are private.

## 6. Dataset and model versions
Repository `saidylive/Newsintel-AI-Master` base commit `a34edb49dbd99d6f91d325ebfeccdb3842ba87f3` + untracked v0.2/v0.3 tooling (sha256 in `18_ARTIFACT_MANIFEST.json`). Published models (HF tags): relevance `c549c9b441a7c`, event-type `cf651b4757647`, evidence `c749dd7cf2726`, NER `c2d3e275106dc` (registry) vs `cb9d7a923e269` (Drive manifest, 2026-07-24), RE `c3350e03a50db`. Split version **v3** (seed 13; manifests in `manifests/`). `xlm-roberta-base` revision unpinned.

## 7. Confidence intervals — where they come from
Percentile bootstrap over groups (articles for end-to-end; normalised sentences for NER/RE proxies; (source,target) units for evidence), 1,000 draws (500/300 in evidence baselines), seed 13. They quantify test-sample variability only, not training-seed variance or label noise; the human-validation analysis (when available) adds Horvitz–Thompson weighting by the recorded inclusion probabilities.

## 8. Research implications
(i) The published headline numbers for relevance and event type are robust to the leaks found (≤ 0.5% rows). (ii) Evidence's pooled number was flattered by FEVER sentence reuse; the news-domain number is not affected and is the one to report. (iii) NER and RE headline numbers are probably inflated by duplicates/shared sentences (strong evidence on NER sample; severe overlap for RE) but the size of the inflation for XLM-R is **unknown until the GPU retraining runs**. (iv) End-to-end quality depends heavily on the protocol; even under the strictest protocol agreement with the silver teacher is low for casualty counts and locations. (v) The three-way confound language × source × era plus teacher heterogeneity means per-language comparisons are not clean.

## 9. Recommended claims (each tied to evidence)
* "We removed training–test leakage from five datasets by grouped re-splitting (NER 17.4% duplicate test sentences → 0; RE 97.1% shared-sentence test pairs → 0; evidence 14.1% → 0; relevance/event type 0.5%/0.2% near-duplicates → 0), with deterministic manifests" [RECOMPUTED].
* "On the original test sets the published relevance, event-type and news-domain evidence results are insensitive to leaked rows; the pooled evidence score drops from 0.687 to 0.660" [RECOMPUTED].
* "A cheap proxy classifier loses 0.09 entity-F1 on NER between versions, with the Bengali slice falling from 0.82 to 0.55 on far fewer sentences; this is reported as evaluation-design sensitivity, not as XLM-R performance" [RECOMPUTED, caveated].
* "End-to-end agreement with silver labels is 0.311 field match, 0.218 relation F1, 0.136 location F1 under the strict event-aligned protocol (provisional, awaiting human validation)" [RECOMPUTED/PROVISIONAL].
* "Historical end-to-end scores were dominated by cross-language string comparison; cross-language normalisation alone moves field match by +0.33" [RECOMPUTED].

## 10. Claims that must NOT be made
Leakage-free; HUMAN-VALIDATED anything; gold/accuracy statements; any XLM-R v3 NER/RE number; "leakage removal caused" a metric change; the e2e_v2 relaxed headline; evidence "target conditioning" improves news-domain F1 (difference not significant); that the v3 splits are balanced across languages (they are not).

## 11. Outstanding experiments and blockers → `17_REMAINING_BLOCKERS.md` (B1–B16)

## 12. Source artifacts for the quantitative claims
`02_SPLIT_STATISTICS_BEFORE_AFTER.csv`, `03_SPLIT_MANIFESTS.json`, `manifests/*.json`, `04_POST_REMEDIATION_LEAKAGE_AUDIT.json`, `05_RETRAINING_CONFIGS.json`, `06_RETRAINING_RESULTS.csv`, `07_COMPONENT_METRICS_BEFORE_AFTER.csv`, `12_STRICT_RELAXED_EVALUATION.csv`, `ablation_summary.csv`, `ablation_newly_accepted_sample_PUBLIC.csv`, `review_sampling_summary.json`, `14_BASELINE_COMPARISON.csv`, `filtered_original_eval.json`, `15_GOLD300_PILOT_READINESS.md`, `manifests/gold300_*.json`, `_agent_notes/*.md|json`; private (not shipped): split files with text, evaluator review cases/key, Gold-300 annotator files/keys. Figures: `figures/fig1–fig4` (PDF/SVG/PNG).
