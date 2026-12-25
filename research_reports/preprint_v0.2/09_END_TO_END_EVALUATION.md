# 09 — End-to-end evaluation investigation (critical priority)

**Bottom line.** The historical end-to-end scores (type acc 0.772, field exact-match 0.132, relation F1 0.032, location F1 0.016) are **HISTORICAL UNVERIFIED** and, from the code alone, are **not interpretable as extraction quality**: the evaluator compares *English LLM-silver strings* with *Bengali surface strings*, scores relations that the predictor cannot emit, and treats the three-label classifier as if it should predict `crop_report`. The 0.13 headline in the README must not be repeated as "the system is 13% accurate". Whether the corrected evaluator moves these numbers a little or a lot **cannot be determined without the Drive data**; the corrected evaluator and exact commands are provided, and the old evaluator and old numbers are preserved.

No number from real data is computed in this report. Every number marked *synthetic* comes from hand-written fixtures in `tests/test_e2e_v2.py`.

## 1. What was evaluated (VERIFIED by code reading)

* **Predictions** come from `pipelines/extraction_pipeline.py` (Colab notebook `colab_generic_ie/07`), which is **not** the five-model ONNX cascade end-to-end. It is a composite: event type from the trained 3-label classifier's scores if `event_type_scores.parquet` exists (else keyword triggers, which can output `crop_report`, else `"unknown"`), the NER model plus weak dictionaries (`WEAK_DICTS`), relations from `extract_relations` falling back to a rule table `TYPE2REL`, and **regex rules** (`apply_rules`) for counts. It emits **exactly one record per article** (`extract_event`, lines 338–387).
* **Reference** is the LLM-teacher Pass-2 silver (`05/06/07/07b_pass2_*.parquet`), merged per article (`merge_silver`: majority-vote type, union of all fields).
* **Alignment**: by `article_id`; 7,012 aligned pairs (documented). Silver articles without a prediction and vice-versa are dropped silently (`evaluate_all.py:147-150`).
* **Evaluator**: `ml/evaluation/evaluate_all.py` (percent-format source of notebook 08). **Preserved unchanged.**

Consequently the headline is an evaluation of "notebook-07 glue pipeline vs LLM silver", not of the published models composed. Do not describe it as the end-to-end performance of the five distilled models.

## 2. Diagnosis per metric

Legend: **C** confirmed by code, **R** refuted by code, **D** mechanism exists, magnitude needs data. Full table with line references: `_agent_notes/e2e_diagnosis.md`.

### Event-type accuracy 0.772 — the least damaged metric
* C: `crop_report` references can never be matched by the 3-label classifier but count in the denominator (`schema.py:11`, `evaluate_all.py:226-227`); share D.
* C: majority-vote merge makes multi-type articles right for at most one type; `"unknown"` counts as wrong.
* R: string/case mismatch; R: "several predictions per article all scored against one merged reference" (predictor emits one record per article; D only if the predictions file contains duplicate `article_id`s).
* D: class imbalance inflation (no per-class table exists).
* Direction of bias: artefacts push this score **down**. 0.772 is plausibly close to a fair silver-agreement number.

### Field exact-match 0.132 — dominated by cross-language comparison
* C (primary): silver categorical values are English enums or free English text (`murder`, `flood`, `Aman paddy`; `events.py:49-76`, and the Pass-2 prompt *instructs* translation to English), predictions are Bengali dictionary tails (`হত্যা`, `ধান`); compared by `norm(str)` equality (`evaluate_all.py:346`).
* C: relation-derived counts (`"৩"`, `"৩ জন"`) vs silver ints; `norm()` is NFC+lower only (no digit mapping). Rule-derived counts are ints (R for those).
* C: attributes are set only for sentences that contain an NER entity and the **first** sentence wins (`extraction_pipeline.py:347,356`).
* C: seven silver field families are **never scored** (`vehicles_involved`, `accident_subtype`, `missing_count`, victim/suspect/arrested counts, `weapons`, `area_hectares`), so the metric covers a narrow, convenient subset; coverage is not reported.
* C: gold is the union over all of an article's events; a hit on *any* gold value counts (inflates).
* Direction: mostly **down** (language/digit/unit mismatch), partly up (union gold).

### Relation F1 0.032
* C: gold relations are *synthesised* from silver fields (`FIELD2REL`) — count relations get numeric tails (`HAS_DEATH_COUNT, "3"`) while predicted tails are NER text spans; rule RE (`TYPE2REL`) cannot emit `HAS_*_COUNT` at all.
* C: `OCCURRED_ON` (verbatim `event_date_text`) and `HAS_PRODUCTION_AMOUNT` gold have no comparable predicted tail; script mismatch as above; substring tail matching (`"1" in "12"`) inflates slightly; mean of per-pair F1 with the empty-gold ⇒ recall 1.0 convention (mixed direction).
* R: persons/organisations inflating gold (silver stores counts, not names, so no gold is created).
* D: how many predicted relations came from the published RE model rather than the rule table at evaluation time — **MISSING** (depends on the notebook-07 run configuration).
* Verdict: structurally near-zero by construction; **not evidence about the RE model**.

### Location entity F1 (exact) 0.016
* C: silver `location_text` is an English translation by instruction (`_pass2_common.COMMON_RULES`), often multi-part (`"Savar, Dhaka"`); prediction = every LOCATION span in the article, Bengali and inflected (`সাভারে`); exact set equality is practically impossible (`evaluate_all.py:192-218`, `extraction_pipeline.py:380`).
* C: the gazetteer-resolved district from stage 09 is never used by the evaluator; precision is diluted by listing every location in the article; no inflection stripping.
* Verdict: **primarily an evaluation artefact**; D only for the residual that would remain after script- and granularity-aware matching.

### Classification of causes (requested taxonomy)
| Cause | Evidence | Applies to |
|---|---|---|
| Schema/ontology incompatibility (3-label student vs 4-label silver; count relations) | C | type acc, relation F1 |
| Normalisation (language, digits, units, inflection) | C | fields, relation, location |
| Event-alignment problems (one prediction vs merged multi-event reference; unscored fields; silent drops) | C (merge), R (duplicate preds) | all |
| Incorrect evaluation implementation | C for location/relations granularity, denominators | location, relation |
| Evidence-selection errors | not exercised: the evaluator never scores evidence sentences | — |
| Genuine extraction error | **D** — the residual after the above is unknown | all |

## 3. Corrected evaluator — `ml/evaluation/e2e_v2.py` (new file; original preserved)

Design (all VERIFIED by tests, not by real data): event-level alignment within each article (Hungarian assignment; unmatched predictions = FP, unmatched references = FN); normalisation of Bengali/ASCII digits, number words, units, vocabulary and locations (GeoNames `BD.txt` + a Bengali place-name map + transliteration-insensitive skeleton); **exact and relaxed** variants reported side by side; explicit tp/ref/pred counts per field, micro and macro aggregates, coverage; event-type per-class P/R/F1 with `crop_report` separate; relations scored only where comparable gold exists, exclusions listed with reasons; seeded bootstrap CIs over articles; a `legacy_scoring()` faithful re-implementation (a test runs the unmodified `evaluate_all.py` on a synthetic fixture and asserts identical arithmetic); `diagnose()` ablation table (cumulative and leave-one-out) attributing change to normalisation, alignment and relaxed matching.

Relaxed matching is lenient by design (10% numeric tolerance, district-level geo match, vocabulary canonicalisation). **Report exact and relaxed together; never report relaxed alone.**

Synthetic demonstration (**SYNTHETIC — 3 hand-written pairs with a *correct* extraction written in Bengali; not a result**):

| config | type acc | field match | relation F1 | location F1 |
|---|---:|---:|---:|---:|
| legacy arithmetic | 0.667 | 0.000 | 0.000 | 0.000 |
| + normalisation | 0.667 | 0.750 | 0.727 | 0.500 |
| + event-level alignment | 1.000 | 1.000 | 0.889 | 0.667 |
| + relaxed matching (full v2) | 1.000 | 1.000 | 1.000 | 1.000 |

This shows the evaluator *can* produce ≈0 for a correct extraction; it does **not** show what the real data would give.

## 4. How to obtain old and new numbers (owner action)

```bash
export R=/content/drive/MyDrive/newsintel-ai
python -m ml.evaluation.e2e_v2 \
  --predictions $R/artifacts/generic/sample_extracted_events.jsonl \
  --silver $R/data/staging --out research_reports/preprint_v0.2/e2e_v2_real \
  --bootstrap 1000 --seed 13
```
Read `e2e_v2_summary.json`: the `legacy` block must reproduce ≈0.772 / 0.132 / 0.032 / 0.016. If it does not, the predictions/silver versions differ from the historical run — report that, do not call the old numbers verified. Then report `v2.fields.{exact,relaxed}`, `diagnostic_ablation.csv` (artefact-vs-error attribution), and `v2.relation_scope`.

## 5. What the paper should say now
* Report the old numbers **as historical and artefact-affected**, with the specific reasons above.
* Do not claim "end-to-end F1" until `e2e_v2` is run on real data **and** a Gold-300 subset provides an independent reference (`13_GOLD_300_READINESS.md`).
* The honest present claim: *per-stage silver-agreement metrics are high; a full-pipeline gold evaluation has not been performed; the only end-to-end silver evaluation is dominated by cross-language and schema artefacts.*

## 6. Real-data confirmation (Drive error files; added later — see `20_DRIVE_INTAKE_RECONCILIATION.md` §5)
* The four historical scores are now **VERIFIED-FILE** (`e2e_eval_summary.json`; location partial F1 = 0.054).
* **Location**: 39,016 error rows; gold is Latin-script (English) and prediction Bengali-script in **94.1%** (36,705) of them; spurious predictions outnumber misses 3.8:1 (30,821 vs 8,195). Confirms hypotheses 4a/4b/4e on real data.
* **Fields**: 7,247 errors ⇒ ≈ 8,350 comparisons. Prediction Bengali-script vs English gold **42.0%**; **prediction missing 49.4%**; Latin-vs-Latin (inflection/format) 8.6%. Missing-prediction share: affected 97.7%, injuries 90.0%, crop 77.1%, production 75.0%, deaths 68.7%, disaster_type 34.5%, crime_type 33.0%. So the low field score is partly a **real recall gap for numeric fields** (predictor rarely emits counts) and partly cross-language comparison.
* **Relations**: 70,527 error rows; count relations (HAS_DEATH_COUNT 2,739, HAS_INJURY_COUNT 1,359 misses) are never produced; OCCURRED_IN (15,557) and OCCURRED_ON (8,946) are massively over-generated.
* The error files cover ≈ 6.3–7.0 k of the 7,012 events: errors are near-universal, not concentrated.
* **Still to run:** `e2e_v2` on the full prediction/silver pairs (not in the Drive folder) to split artefact vs genuine error quantitatively; the aggregates above show both components exist.

## 7. Corrected evaluator on the real data (second Drive intake; `22_ROOT_FOLDER_INTAKE.md`, `drive_results/e2e_v2_real/`)

Inputs: `artifacts/generic/sample_extracted_events.jsonl` (7,012 article records) × Pass-2 silver parquets (7,020 articles, 9,617 events).

1. **Legacy reproduction (VERIFIED):** `legacy_scoring()` returns **0.772 / 0.132 / 0.032 / 0.016** with 7,012 aligned pairs and 8,348 field comparisons — exactly the historical values. This validates the evaluator re-implementation and shows the Drive files are the data behind the historical report.
2. **Corrected v2 (relaxed headline; provisional):** event-type accuracy **0.780** (95% CI 0.771–0.788), field exact-match **0.320** (0.307–0.330), relation F1 **0.282** (0.275–0.287), location F1 **0.247** (0.240–0.252). **Exact** variants: relation micro-F1 0.197, location F1 0.061.
3. **Ablation (diagnostic_ablation.csv):** moving from legacy semantics to normalisation alone changes field EM 0.085 → 0.416, relation F1 0.011 → 0.241, location F1 0.007 → 0.068 (digits/units/vocabulary/gazetteer); event-level alignment then lowers field EM to 0.310 (different denominator); relaxed matching lifts location F1 to 0.247. Leave-one-out: removing normalisation drops field EM to 0.076.
4. **What remains after correction (genuine gaps):** event recall 0.724 (the predictor emits one event per article while silver has 9,617 events in 7,020 articles — 27.7% of silver events are unreachable by design; precision 0.992); death_count F1 0.234 (recall 0.166, only 1,595 predictions for 3,783 references), injury_count 0.316 (recall 0.226), affected_count and yield_value 0; location: 26,964 predictions for 8,826 references (precision 0.16 relaxed) though recall 0.50; crime→accident confusions 399 and 354 crime items typed `unknown`; crop_report 30/61 recovered by keyword fallback.
5. **Reading:** the historical scores understated the pipeline by 2–15× (field 0.13→0.32, relation 0.03→0.28, location 0.02→0.25), mainly because of cross-language strings, digits/units and location granularity; but even corrected, numeric-field extraction and location precision are weak. Relaxed matching is lenient (10% numeric tolerance, district-level geo match) — report exact and relaxed together and validate on Gold-300.
Caveat: the evaluator was only synthetic-tested before this run; the real-data result needs a manual spot-check of ~100 matched pairs before being cited as final.
