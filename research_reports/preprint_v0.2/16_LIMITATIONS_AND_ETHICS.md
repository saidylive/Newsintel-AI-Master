# 16 — Limitations and ethics (for the manuscript)

## Limitations (each tied to evidence)
1. **No human ground truth.** All labels are LLM-silver, rule-derived, public-dataset or random-negative assumptions (`04`). Every reported metric is *agreement with a teacher ensemble*. Gold-300 is planned (`13`).
2. **Heterogeneous teacher.** Qwen2.5-7B (Ollama), Qwen2.5-14B-AWQ (vLLM), Llama-3.3-70B and Llama-3.1-8B (OpenRouter) all contributed; no per-row teacher id; the Pass-1 confidence is saturated (≈1.0) and uninformative.
3. **Language imbalance and Bengali weakness.** The corpus is 98.5% Bengali by count (702,394 of 713,239) yet the silver prompts force English structured output; evidence-selector bn-F1 is 0.588 vs 0.596 in-domain overall; other models have no per-language breakdown. Teacher quality on Bengali is unmeasured.
4. **Prefilter loses ≈ 10.6% of teacher-positive articles** (recall 89.4% on 179 positives, selection-biased reference). Downstream counts are lower bounds.
5. **Leakage risks** (`11`): row-level splits (relevance, event type, NER, RE), no near-duplicate/incident/source control, thresholds selected on the reported rows, unverified lineage↔split association.
6. **Provenance conflicts**: README/registry metrics (lineage A) vs Aug-11 INT8 rescoring (lineage B) differ materially (event-type macro-F1 0.884 vs 0.9587; relevance operating point 0.0982 vs 0.81); configured vs documented epochs/learning rate disagree for the detector and classifier; relevance row counts differ between snapshots (3,218 vs 4,038 test rows).
7. **End-to-end results are artefact-dominated** (`09`); no valid end-to-end quality estimate exists.
8. **Narrow ontology**: three event types for students; `crop_report` (57–61 items) unsupported; 11 entity types with several starved (QUANTITY n=1, HAS_CROP n=2).
9. **Domain scope**: Bangladeshi online news 2024-era (date range not fully recovered); some extracted events are foreign (349 unresolved foreign locations); no cross-outlet or temporal hold-out.
10. **Single-seed point estimates, no confidence intervals**; no significance tests.
11. **Efficiency claims unmeasured**: no latency/throughput/memory for ONNX INT8, no INT8-vs-FP32 accuracy.
12. **Verification ≠ correctness**: the 97.15% span-resolution rate checks quote existence only.
13. **Geocoding**: GeoNames BD gazetteer; Bengali-name normalisation drops vowel signs (`\w` regex), increasing collisions; 87.0% resolution of attempted.

## Ethics, safety and governance
* **Data rights.** Articles are third-party copyrighted content scraped by Kaggle uploaders; licences are unrecorded. The corpus is not redistributed; release IDs/hashes only. Verify terms of each source before any dataset release (`docs/datasets/data-governance.md`).
* **Model licence.** Code Apache-2.0; weights CC-BY-NC-4.0 (`LICENSE-MODELS`); training used CC-BY-SA-type public datasets (WikiANN, FEVER, HotpotQA) — compatibility analysis not written (CONFIRM each card).
* **Harm potential.** Systems extracting crimes with named suspects/victims can cause defamation or re-identification harm. Reported events are *allegations in news*, not facts; the product must carry source links (it does) and should not publish person-level attribution. The schema stores `victim_count/suspect_count/arrested_count` only (no names) — keep it so; NER `PERSON` outputs should not feed public dashboards without review.
* **Bias.** Source-selection bias (online English/Bengali outlets), urban over-representation, gazetteer coverage bias, and teacher-language bias (English-translated fields) can skew district-level statistics; do not use for resource allocation without gold validation.
* **Dual use / surveillance**: low; mitigated by not publishing person-level data.
* **Teacher cost/energy**: reported teacher cost $0.364 (OpenRouter) plus local GPU/CPU time; GPU hours for training are MISSING.
* **No human subjects** were annotated; Gold-300 annotators will need fair pay, consent and guideline exposure to violent content (crime/disaster) — plan a content-warning and opt-out policy (PROPOSED).
* **Honesty rules for the preprint**: say "silver agreement", never "accuracy"; state the lineage of each number; do not cite 758k or 38,120; do not claim "target-conditioned" evidence selection or "leakage-free".

## Additions after the Drive intake
14. **NER evaluation is ≈ 82% encyclopaedic** (WikiANN pooled splits) and Bengali news NER is effectively unevaluated (2 of 1,000 sampled test sentences); news-domain silver F1 ≈ 0.79 on 246 entities.
15. **Evidence in-domain F1 0.596 is mostly a Bengali number** (82.6% of 7,555) with precision < 0.5; news-domain ranking cannot be re-derived (no article id).
16. **The student relevance gate is non-selective** in pipeline use (85.3% of prefiltered articles pass) and its test set contains only teacher-classified articles.
17. **RE macro-F1 averages 14 of 19 classes**; five classes have no test examples and two have 1–2.
18. **Numeric-field extraction recall is very low in the end-to-end pipeline** (deaths 69%, injuries 90%, affected 98% of attempted comparisons had no prediction).

## Corrections and additions after the root-folder intake
* Correction to item 6: the Aug-11 rescoring numbers belong to a different dataset (lineage B) and are not evaluations of the published bundles; the published numbers are internally consistent and independently reproduced.
* Correction to item 7: the end-to-end scores are *partly* artefacts: corrected (relaxed, provisional) scores are 0.78 / 0.32 / 0.28 / 0.25 — still weak for numeric fields and locations.
* 19. **RE split leakage is severe** (97.1% of test pairs share a training sentence); **NER has 17.4% duplicate test sentences**.
* 20. **Language performance gap and prior shift**: English F1 0.74 (relevance) / 0.81 (event-type macro) vs Bengali 0.93 / 0.89; teacher event rate bn 78% vs en 27%.
* 21. **Silver provenance**: 35% of Pass-1 labels have no logged teacher; teacher base rates differ 58.6%–91.1%; 8.8% of all LLM calls failed; **no Prothom Alo and no Bengali articles after 2020 in the labelled set**; era/source/language confounded; invalid publication dates (min 1947, 989 null).
* 22. **Event recall ceiling**: the one-event-per-article predictor cannot represent 27.7% of silver events.
* Ethics: the corpus spans 2007–2025 news from five outlets; republication rights unverified; do not release article text.
