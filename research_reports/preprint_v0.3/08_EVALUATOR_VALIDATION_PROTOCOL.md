# 08 - Evaluator validation protocol (human review of the end-to-end evaluator)

**Status: PLANNED. No human judgment exists.** Evidence labels used below: RECOMPUTED = computed from the real prediction and silver files (private); SYNTHETIC = unit-test fixtures; PLANNED = not yet executed.
Everything in this file about *sampling* is RECOMPUTED (the sampling frame and the draw are real); everything about *judgments* is PLANNED. The validation script reports `AWAITING_HUMAN_VALIDATION` until reviewer files exist (`11_EVALUATOR_VALIDATION_RESULTS.json`).

## 1. What is being validated
The decision rules of protocol **P3_relaxed** (`ml/evaluation/e2e_protocols.py`) - normalization (unicode, digits/units, cross-language vocabulary, gazetteer keys), event alignment and four relaxed rules (`R_NUM_REL10`, `R_CAT_SUBSET`, `R_GEO_DISTRICT`, `R_GEO_SKEL`) - plus the *shadow decision* of the earlier `e2e_v2` relaxed matcher on the same pairs. The question is "does the evaluator accept exactly the pairs a bilingual human would call the same information, and reject the others?" It is **not** a validation of the model, and it is **not** a validation of the silver (LLM-teacher) labels - the `IRL` judgment exists precisely to keep those two apart.

## 2. Sampling frame (RECOMPUTED)
* Inputs: 7,012 prediction records x 9,617 Pass-2 silver events (7,020 articles), protocol P3 run with case logging (`ml/evaluation/build_review_package.py`, seed **13**).
* Frame = 51,923 decision items: field-level and relation-level pairs/non-pairs of the aligned event pairs, plus event-pair alignment items for the 1,450 articles with >=2 reference events that carry a prediction.
* An *item* is one of: `value_pair` (predicted value vs reference value), `missing_reference` (predicted value / relation without reference counterpart), `missing_prediction` (reference value without any predicted value for that field in the aligned pair), `event_pair` (aligned predicted event vs reference event).
* Strata are **disjoint**: an item belongs to the first matching stratum in the order listed below. Because location pairs dominate, relaxed-rule and e2e_v2-only strata are evaluated *before* the generic Bangla-English / rejected / exact strata.
* Design = stratified simple random sampling without replacement inside each stratum; inclusion probability pi_h = n_h / N_h. If N_h < planned n the whole stratum is taken (pi = 1). Total n = 100 cases from 100 distinct articles (no article appears twice; context fetched for all: 0 missing).

| stratum | population_N_h | sampled_n_h | pi | description |
|---|---|---|---|---|
| SR | 22164 | 8 | 0.00036 | spurious relation: predicted comparable relation with no reference counterpart |
| MP | 3782 | 8 | 0.00212 | missing prediction: reference value with no predicted value for the field in the aligned pair |
| RO:R_GEO_DISTRICT | 565 | 4 | 0.00708 | relaxed-only match (corrected rule R_GEO_DISTRICT) |
| RO:R_GEO_SKEL | 137 | 4 | 0.02920 | relaxed-only match (corrected rule R_GEO_SKEL) |
| RO:R_CAT_SUBSET | 143 | 4 | 0.02797 | relaxed-only match (corrected rule R_CAT_SUBSET) |
| RO:R_NUM_REL10 | 6 | 4 | 0.66667 | relaxed-only match (corrected rule R_NUM_REL10) |
| V2R:num | 86 | 4 | 0.04651 | rejected by corrected P3 but accepted by e2e_v2 relaxed: numeric |
| V2R:cat | 5 | 4 | 0.80000 | rejected by corrected P3 but accepted by e2e_v2 relaxed: categorical |
| V2R:loc | 2757 | 4 | 0.00145 | rejected by corrected P3 but accepted by e2e_v2 relaxed: location |
| NM | 492 | 10 | 0.02033 | numerical mismatch: both sides numeric, unequal, rejected by P3 and by e2e_v2 |
| BL | 8652 | 10 | 0.00116 | Bangla-English location pair (cross-script), any decision except relaxed/v2-only already stratified |
| RJ | 1753 | 8 | 0.00456 | rejected pair (other fields/locations): both values present, evaluator rejected |
| EX | 9931 | 12 | 0.00121 | exact (strict) match |
| EV9 | 486 | 8 | 0.01646 | ambiguous event alignment: blind alignment and e2e_v2 similarity pick different reference events |
| EV6 | 964 | 8 | 0.00830 | different events within the same article (>=2 reference events), blind alignment agrees with v2 |

The first column set is also in `review_sampling_summary.json`. The per-case stratum, inclusion probability, evaluator decision, rule id and e2e_v2 decision are in the **private key** (`<private>/evaluator_review/review_key.csv|json`) and are never shown to reviewers.

Coverage of the requested situations: exact matches (EX); relaxed-only matches (RO:*); rejected matches (RJ, NM, V2R:*); Bangla-English location mismatches (BL); numerical mismatches (NM, V2R:num); different events in the same article (EV6, EV9); spurious relations (SR); missing predictions (MP); ambiguous event alignments (EV9).

## 3. Reviewer materials (private; blinded)
`<private>/evaluator_review/review_cases.csv` (+ `.jsonl`): `case_id` (opaque HMAC), `article_id` (opaque), `item_type`, `field`, `context_title`, `context_text` (title + first 1,200 characters of the article), `snippet_pred` (window around the predicted string if it occurs verbatim), `snippet_ref_evidence` (the silver event's own evidence spans), `predicted_value`, `reference_value`, `other_reference_events` (event items only) and blank `reviewer_id, judgment, secondary_judgment, confidence_1to3, notes`. Row order is shuffled with the seed. The reviewer **does not see** the evaluator decision, the rule id, the stratum, the inclusion probability or the e2e_v2 decision. The `item_type` label (e.g. `missing_prediction`) is shown because the task differs; it reveals nothing about how the evaluator scored a *paired* item.
Template with SYNTHETIC worked examples: `09_EVALUATOR_HUMAN_REVIEW_TEMPLATE.csv`; instructions: `10_EVALUATOR_HUMAN_REVIEW_GUIDELINES.md`. The article text stays in the private workspace; it must not be committed or put in the transfer package.

## 4. Requirements for "two independent reviewers"
1. Two people, each fluent in Bangla and English, at least one familiar with Bangladeshi administrative geography (division > district > upazila).
2. Each works from their **own copy** of `review_cases.csv`, saves `reviewer_A.csv` / `reviewer_B.csv`, and does not see the other's file, the key, or any evaluator output; no discussion of cases until both files are frozen (hash the frozen files).
3. Neither is the author of the evaluator or of the silver labels' prompts; the reviewers must not use an LLM to pre-fill judgments (an LLM-filled file is not human validation).
4. Agreement is computed on the frozen files **before** adjudication (raw agreement, Cohen's kappa on the 6 classes and on the match / not-match / ambiguous collapse, Krippendorff nominal alpha, with bootstrap CI for kappa). Pre-set action level: if 6-class kappa < 0.6 the guidelines are revised and the disagreements re-reviewed before any evaluator metric is quoted.
5. A third adjudicator (or reviewer consensus recorded case-by-case) resolves disagreements into `adjudicated.csv` (`case_id, final_judgment`). Only then is the status `HUMAN_VALIDATED`. With one reviewer the status is `SINGLE_REVIEWER_PROVISIONAL`; without adjudication it is `PENDING_ADJUDICATION` and no matcher metric is produced.

## 5. Planned analyses (PLANNED; implemented and unit-tested on SYNTHETIC judgments in `ml/evaluation/validate_evaluator.py`)
* Mapping: `CSM` -> human match; `IM`, `IRL`, `IMP`, `IEA` -> human non-match; `AI` excluded (reported as a count). Evaluator accepted = strict or relaxed match (or "aligned" for event items).
* Acceptance precision, acceptance recall, F1, **false acceptance rate** (accepted but not a match / all non-matches), **false rejection rate**, raw agreement and Cohen's kappa between evaluator and human - for P3 and, on the same paired cases, for the e2e_v2 relaxed decision (`v2_decision` in the key).
* Both unweighted (describes the sample) and **Horvitz-Thompson weighted** (weight 1/pi_h; describes the item population) estimates; percentile bootstrap CIs resampling cases within strata (1,000 draws, seed 13). With n_h as small as 4 the CIs of per-rule results will be wide; per-rule results are reported with Wilson intervals and must not be over-read.
* Agreement by matching-rule category (strict, each relaxed rule, rejected-by-stratum, aligned).
* Silver vs matcher: share of `IRL` (reference label wrong) and `IMP` (prediction wrong) among judged items, overall and per stratum - this is the first independent estimate of how much of the "error" in end-to-end silver agreement is silver noise rather than model error.
* Event alignment: share of `IEA` among aligned event pairs, separately for EV6 and EV9.
* Decision rule for the primary protocol (see `13_EVALUATOR_ABLATION_REPORT.md` section 5): P2 stays primary only if its false-acceptance rate is low and P3's relaxed rules show human precision high enough (pre-registered threshold: lower Wilson bound >= 0.8 per rule) to be reported as "relaxed" results; any rule failing it is reported as excluded.

## 6. Limits of this design
* n = 100 is a **diagnostic** sample, not a precise estimator of population error rates for rare strata; HT weighting extrapolates from 4-12 cases per stratum.
* The frame contains only articles that have silver events; it cannot evaluate false-positive event detection (no non-event articles are in the prediction file).
* Reviewers judge against the article text, not against the silver; if both the silver and the model are wrong in the same way the pair is a `CSM` (match) of two wrong values - this is flagged by the secondary judgment column and counted separately.
* Silver-reference correctness measured here is *local* (does the article support the field?), not a substitute for the Gold-300 annotation.

## 7. Commands
```bash
# build the package (already run; seed 13). Needs the private data; writes only to --private-dir and the summary JSON.
python -m ml.evaluation.build_review_package --predictions $R/artifacts/generic/sample_extracted_events.jsonl \
  --silver $R/data/staging --articles $R/data/staging/02_cleaned_articles.parquet \
  --private-dir <private>/evaluator_review --public-dir research_reports/preprint_v0.3
# after two reviewers + adjudication:
python -m ml.evaluation.validate_evaluator --key <private>/evaluator_review/review_key.csv \
  --reviewer-a reviewer_A.csv --reviewer-b reviewer_B.csv --adjudicated adjudicated.csv \
  --out research_reports/preprint_v0.3/11_EVALUATOR_VALIDATION_RESULTS.json --bootstrap 1000 --seed 13
```
