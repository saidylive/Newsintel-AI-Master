# 10 — Error analysis (what the recovered artefacts support)

Per-example error files (`ner_errors.csv`, `re_errors.csv`, `json_field_errors.csv`, confusion matrices) are written by the evaluator to `reports/generic/` on the Drive and are **not in this checkout** (MISSING). This document therefore contains only (a) errors observable in committed notebook outputs, (b) error mechanisms established by code reading, and (c) the analyses still to run. Nothing here is a measured error rate on held-out data unless it says so.

## A. Observed in executed outputs (VERIFIED)

| # | Observation | Source | Implication |
|---|---|---|---|
| A1 | Prefilter drops teacher-positive articles: recall **89.4%** (160/179), specificity 63.9% (621/972 negatives dropped); 02b prints "recall below 95%" | `02b_prefilter` output | ≥ ~11% of teacher-detectable events are never seen by any downstream stage |
| A2 | Pass-1 confidences are saturated (means 0.985–0.995; medians 1.0; only 2 disaster events < 0.7) | `12_evaluation` JSON | the 0.7 fallback router never triggered meaningfully (2 router calls); teacher self-confidence is uninformative |
| A3 | Teacher false positives pass Pass-1: "Manila, Beijing agree to 'de-escalate'", "Civil war in Myanmar: …" appear in the accident Pass-2 input; an event located in "Hathras district, Uttar Pradesh" was extracted | `05_pass2_accident`, `11_clustering` outputs | Non-Bangladesh and non-incident articles contaminate silver; `foreign_location` accounts for 349 of 1,066 unresolved locations |
| A4 | Pass-2 JSON failure ("Unterminated string") for a Prothom-Alo-style Bengali article | `05_pass2_accident` log | long Bengali outputs may truncate; failure counts per stage MISSING |
| A5 | Verification drops 262/9,197 events (2.8%) with no resolvable evidence span; 19 pass with range warnings (accident.death_count 9, crime.arrested_count 7, crime.suspect_count 4, accident.injury_count 2, disaster.death_count 1) | `08_verification` | span existence ≠ correctness; wrong-but-quoted counts pass |
| A6 | Location resolution 87.03% of attempted; unresolved 1,066 = foreign 349 + low coverage 385 + no match 332; 717 of 8,935 events have no location text | `12_evaluation` JSON | Bengali locality coverage of the GeoNames gazetteer is the main loss (INFERRED from `low_match_coverage`) |
| A7 | Numbers located back in the article body: 2.0% (README) | README (HISTORICAL UNVERIFIED) | the span-level number-grounding step is nearly non-functional; needs a re-run and denominator |
| A8 | Linear-head vs XLM-R: relevance 0.799 → 0.909 macro-F1; event-type 0.862 → 0.962 micro-F1; evidence 0.729 → 0.793 macro-F1 | `colab_build_classifiers` output | fine-tuning is worth ~4–11 F1 points over frozen MiniLM embeddings + logistic regression on the same split (VERIFIED as recorded; single seed) |
| A9 | Event-type linear-head per class on 1,307 rows: disaster P 0.677 / R 0.924 (F1 0.781) is the weakest; crime F1 0.921 | same | disaster is over-predicted by the baseline (precision < recall); consistent with the 0.75 published disaster threshold being the highest |

## B. Documented per-class weaknesses (HISTORICAL UNVERIFIED — `evaluation-status.md`)

* **NER**: `DATE` F1 0.555 (n=105), `NUMBER` 0.743 (n=131), `ORG` 0.773 (n=2,302) are the weakest populated classes; `QUANTITY` (n=1) and `FACILITY` (not reported) are un-evaluable. Exact-span scoring penalises Bengali agglutinated suffixes and the `BANGLA_SUFFIX_MAX = 3` heuristic that created the weak labels (a label-noise source INFERRED from code).
* **RE**: macro-F1 0.782 **includes** `NO_RELATION` (F1 0.951, 57.8% of the 12,373 test pairs). Excluding it lowers the macro; `INVOLVES_ORG` 0.619 and `PART_OF` 0.794 are the weakest populated relations; `HAS_CROP` (n=2) and `HAS_PRODUCTION_AMOUNT` (n=1) are 0.000 because they are starved, not because the model failed. Only 12 of 19 relation classes have published per-class numbers (7 MISSING: INVOLVES_PERSON, HAS_INJURY_COUNT, HAS_DAMAGE_COUNT, HAS_AFFECTED_COUNT, ARRESTED_BY, REPORTED_BY, ALIAS_OF).
* **Evidence**: in-domain F1 0.596 vs blended 0.687; bn-only F1 **0.588**. Public benchmark rows R@1 0.96–0.98 vs 0.81 in domain.

## C. Error mechanisms established by code reading (CONFIRMED_BY_CODE)

1. **Language asymmetry in the teacher itself** — Pass-2 prompts force English `location_text`/`event_date_text`/`summary`, but evidence quotes stay Bengali. Any metric that compares those silver strings to Bengali surface forms is unmeasurable without translation/transliteration. (`_pass2_common.py` rules.)
2. **Evidence-label construction is language-biased** — the "trigger + extracted fact" arm of `label_evidence` matches the English-translated location/date against the sentence, so it cannot fire for Bengali sentences; Bengali positives come only from the LLM-quote overlap arm (`colab_build_classifiers` cell 14). Expect lower Bengali recall of positives *by construction* (consistent with bn-F1 0.588; INFERRED, untested).
3. **Evidence input mismatch** — the registry says (target, sentence) pairs; the scored checkpoint was trained on single sentences (commit a34edb4). Serving with the declared format underperforms.
4. **Easy-negative assumption in relevance** — random corpus articles are labelled non-event without LLM review; any true event among them is a label error. Notebook source (`N_RANDOM_NEG = 20_000`) and stored output (6,000 added) disagree.
5. **Closed three-class router** — `crop_report` cannot be routed; the 57–61 crop items are always mis-typed or dropped in student-only runs.
6. **Silver heterogeneity** — labels come from at least four teacher models (see `04`), with no per-row model column to stratify error.

## D. Analyses still to run (ordered by value/cost)

| Analysis | Needs | Cost |
|---|---|---|
| Per-language × per-source metrics for all five models (resolves the biggest unknown; expect Bengali < English) | prediction files + `language`/`source` columns | minutes on CPU |
| Confusion matrices + threshold curves for relevance/event-type with bootstrap CIs | held-out probabilities | minutes |
| Teacher-ensemble stratification (error vs teacher model) | `llm_calls.jsonl` | minutes |
| `e2e_v2` old-vs-new + ablation (artefact vs genuine error) | `sample_extracted_events.jsonl` + Pass-2 parquets | minutes |
| Manual error taxonomy on 200 stratified model errors (needed by reviewers; first Gold-300 pilot items can double as this) | annotators | ≈10–15 h |
| Prefilter-miss analysis: 19 missed positives by type and language | `02b_prefilter_decisions.parquet` | minutes |

## E. Real-data additions (Drive `reports/generic`; aggregates in `drive_results/`, details in `20_DRIVE_INTAKE_RECONCILIATION.md`)
| # | Observation | Evidence | Status |
|---|---|---|---|
| E1 | Evidence selector over-selects on news: precision 0.490 vs recall 0.761 (≈ 1.55 predicted per gold positive); Bengali news F1 0.588 (n=6,237) vs English 0.642 (n=1,318); EVENT-type targets F1 0.581 vs CLAIM 0.924 | recomputed from `evidence_test_predictions.parquet` | RECOMPUTED |
| E2 | NER news-domain (silver) F1 ≈ 0.79 on 132 sentences / 246 entities vs 0.83 overall; LOCATION 0.63 (n=75) and DATE 0.54 (n=15) in that slice; Bengali news NER has 2 test sentences | recomputed from 1,000-row sample | RECOMPUTED (sample) |
| E3 | RE: errors are concentrated in `INVOLVES_ORG` (F1 0.619, n=85), `PART_OF` (0.794, n=558), `REPORTED_BY` (0.842, n=48); starved `HAS_CROP`/`HAS_PRODUCTION_AMOUNT` = 0 | `re_per_relation_metrics.csv` | VERIFIED-FILE |
| E4 | Relevance at the recall-first threshold: 103 FP vs 28 FN of 1,124; specificity 0.726 ⇒ 27% of non-events pass the gate | confusion counts | RECOMPUTED |
| E5 | Student gate non-selective on real pipeline data: 85.3% of prefiltered articles pass; 96.9% of those receive an event type | `pipeline_funnel.json` | VERIFIED-FILE |
| E6 | End-to-end: location errors 94.1% English-gold vs Bengali-prediction; 49.4% of field errors are missing predictions (affected 97.7%, injuries 90.0%, deaths 68.7%); count relations never produced | error CSVs | RECOMPUTED aggregates |
Still to do on real data: manual taxonomy of ~200 stratified model errors (Gold-300 pilot), per-language breakdown for relevance/event-type/RE (needs prediction files), error vs teacher-model stratification (needs `llm_calls.jsonl`).

## F. Real-data additions from the root-folder intake (`22_ROOT_FOLDER_INTAKE.md`)
| # | Observation | Status |
|---|---|---|
| F1 | Gate behaves very differently by language: Bengali recall 0.980 but specificity 0.581 (85.7% flagged); English recall 0.778, F1 0.737 (n=172) | RECOMPUTED |
| F2 | Event-type: English macro-F1 0.807 vs Bengali 0.893; `thedailystar` 0.786; crime→accident 399 and crime→unknown 354 errors in the pipeline; disaster recall 0.685 | RECOMPUTED |
| F3 | Pass-1 teacher disagreements are systematic: event rate 58.6% (Qwen-7B) vs 91.1% (Qwen-14B-AWQ) vs 75.5% (Llama-8B); 35% of labels have no logged provenance | RECOMPUTED |
| F4 | vLLM teacher unreliability: 578/840 Pass-1 and 776/1,996 Pass-2 accident calls errored (connection) — retries masked in cache | RECOMPUTED |
| F5 | NER duplicate-sentence inflation: 0.953 vs 0.813 F1 on duplicates vs non-duplicates (1,000-sentence sample) | RECOMPUTED (sample) |
| F6 | RE: 97% of test pairs have their sentence in training; macro-F1 0.782 should be re-estimated after a sentence-level re-split | RECOMPUTED |
| F7 | End-to-end: death_count recall 0.166, injury 0.226, affected 0.0 (n=80); location 3 predictions per reference | RECOMPUTED (provisional evaluator) |
