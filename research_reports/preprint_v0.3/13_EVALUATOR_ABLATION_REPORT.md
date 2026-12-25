# 13 - Evaluator ablation, defect audit and strict/relaxed protocols

Evidence labels: **RECOMPUTED** = recomputed on the real prediction file (`sample_extracted_events.jsonl`, 7,012 article records) x Pass-2 silver (9,617 events, 7,020 articles) with seed 13 and 1,000 bootstrap resamples over articles (private inputs; this file contains only aggregates). **SYNTHETIC** = unit tests (`tests/test_e2e_protocols.py`, `tests/test_validate_evaluator.py`). **PROVISIONAL** = RECOMPUTED but resting on rules no human has validated. **PLANNED** = not executed.
Silver is an LLM teacher, not human gold: *every* number below is agreement with the teacher, and the differences between protocols are differences of **measurement protocol, not model improvements**.

## 1. Summary
* P0 reproduces the historical numbers exactly (type 0.772, field 0.132, relation 0.032, location 0.016): RECOMPUTED, VERIFIED against `legacy_scoring`.
* The strict normalized, event-aligned protocol P2 gives field match 0.311, relation F1 0.218, location F1 0.136; the e2e_v2 relaxed headline (0.320 / 0.282 / 0.247) is **higher** than P2/P3 mainly because of rules that accept ambiguous or coarser locations and +-1 counts (section 4). With the e2e_v2 behaviours switched on in the new engine (`P3_v2_compat`) the numbers are 0.321 / 0.273 / 0.237 (not identical to e2e_v2 because the unit of a location is a segment rather than a whole string).
* Nearly all of the gain from the legacy numbers to P1/P2 comes from **cross-language value normalization** (field +0.33 on its own; leave-one-out -0.25). Unicode, number/unit and gazetteer normalizations each change the headline by <= 0.02 in aggregate (individually <= 0.01) (but do change individual pairs).
* **No protocol has been validated by humans.** The 100-case human-review package is built (`08`-`10`) and the validator reports `AWAITING_HUMAN_VALIDATION`.

## 2. Defect and risk list for `ml/evaluation/e2e_v2.py` (B2)
Severity = effect on the validity of a published number. "Test" = reproducing SYNTHETIC test in `tests/test_e2e_protocols.py`. "Real" = RECOMPUTED magnitude on the real run (rule *categories*, not verified errors).

| ID | Sev | e2e_v2.py | Defect / risk | Test | Real-data magnitude |
|---|---|---|---|---|---|
| D1 | **High** | :644 | counts accepted within `max(1, 10%)`: 0~1, 1~2, 9~10 are "relaxed matches"; small integers dominate the count fields | `test_small_integer_tolerance_defect_9_vs_10_and_0_vs_1` | 64 field + 3 relation pairs accepted only by the +-1 rule; single rule `R_NUM_V2TOL` on P2: +98 matches |
| D2 | **High** | :276-289, :292-322 | gazetteer: name shared by several districts resolved by popularity (`min(rank, -pop)`), skeleton path returns *all* admin units with that skeleton, multi-word span falls back to the **first word that resolves**, no ambiguity flag; relaxed matching then treats any shared district as a match | `test_location_ambiguity_not_accepted_by_default`, `test_division_vs_district_and_different_districts` | of 3,516 relaxed-only field pairs: 1,018 via single-word fallback, 517 ambiguous, 227 skeleton; 217 of 15,032 distinct predicted segments name a place in >1 district |
| D3 | **High** (reporting) | :548, :883 | headline key `field_exact_match` is computed from the **relaxed** variant (default `relaxed=True`); "event_type_accuracy" headline excludes crop_report references | `test_v2_headline_named_exact_is_the_relaxed_variant` | e2e_v2 "field_exact_match" 0.320 is relaxed; its exact value is 0.310; location 0.247 relaxed vs 0.061 exact |
| D4 | Med-High | :731-744 | event alignment similarity uses the *scored* values (location, counts, type) to pick the reference -> circular, optimistic; text Jaccard is 0 across languages | `test_blind_alignment_does_not_use_scored_values_but_v2_similarity_does` | P2 with v2 similarity vs blind: +672 / -588 matches (aggregate field match 0.312 vs 0.311; the predictor emits one event per article, so effect is bounded) |
| D5 | Medium | :629, :649, :667-674 | location unit = the whole reference string ("Savar, Dhaka" = 1 unit; two correct predicted spans -> 1 TP + 1 FP); `_dedupe` merges different places in the same district **even in the exact variant**; exact equality is a string equality of a 90-name map | `test_multi_part_reference_is_scored_per_segment` | v2 exact location F1 0.061 vs strict segment-level P2 0.136 (unit + gazetteer-entity effect, not a model change) |
| D6 | Medium | :94-119 | `parse_number` takes the first number in any string and maps "a"/"an" to 1; "17-year-old" -> 17, "3 or 4" -> 3, "twenty five" -> 20 | `test_ambiguous_numeric_strings_are_not_numbers`, `test_bangla_digits_number_words_lakh_crore` | 3 of 545 string-typed predicted counts parse in v2 but are rejected by the strict parser (age/measure suffix); small but meaning-changing |
| D7 | Medium | :166-190, :652 | categorical relaxed rule = any shared token, incl. stop words; `paddy`->`rice` makes `Aman paddy` ~ `Boro paddy` | `test_categorical_overlap_via_shared_generic_token_rejected_by_default`, `test_stop_tokens_do_not_create_categorical_matches` | 6 partial-overlap + 1 stop-token pairs (small); 125 hypernym (subset) pairs |
| D8 | Medium | :570-584, :638-639 | `yield_unit` is not read, unit categories (tonne/hectare/rate) are not compared; an unparseable value falls back to normalized-text equality | `test_units_and_unit_category` | only 6 reference yield values exist: negligible here, wrong in general |
| D9 | Medium | :733, :751-756, :830-855 | alignment uses type (0.35) and a 0.2 threshold, so type errors in multi-event articles can become unmatched pairs instead of type errors (selection effect on type accuracy); type headline drops crop_report refs from the denominator; every prediction record incl. `unknown` is an "event" | `test_metric_denominators_and_crop_report_separate` | type 0.780 (v2, supported classes) vs 0.772 (all aligned incl. crop_report); event precision 0.992 (v2) vs 1.000 (blind alignment) |
| D10 | Medium | :710-728 | relation score uses (relation, tail) only: **head is ignored**, direction is not checked; relation values re-score the same strings as the field attributes (not independent evidence); duplicate predicted tails count as separate FPs unless identical after normalization | `test_relation_without_reference_counterpart_is_false_positive_and_head_is_ignored` | relation F1 is a re-statement of field/location agreement; not evidence about the RE model |
| D11 | Low-Med | :135, :158-165 | vocabulary maps `fraud`, `প্রতারণা`, `নদীভাঙন` -> `other` (many-to-one); Bengali suffix stripping removes `র`/`ে` generically; English plurals are not normalised (`trucks`) | `test_cross_language_vocabulary_and_english_plurals` | 17 crime + 16 disaster predicted values mapped to `other` |
| D12 | Low | :891 | CIs only for 4 headline numbers, default 200 draws | - | fixed in `e2e_protocols` (every metric, 1,000 draws) |
| D13 | Info | - | the evaluation set has **no non-event articles**: event-detection precision is 1.000 by construction and false-positive events cannot be measured | `test_metric_denominators_and_crop_report_separate` | all 7,012 prediction articles have silver events |
| D14 | Info (verified OK) | :95-97 | null vs 0: `None`/NaN/"none" are dropped, `0` is kept -> unknown != 0, as intended; but D1 then accepts 1 for 0 | `test_null_vs_zero` | 6 reference zero deaths, 4 predicted zero deaths |

Verified correct: legacy reproduction (type 0.772 / field 0.132 / relation 0.032 / location 0.016, 7,012 pairs, 8,348 comparisons); NFC / ZWJ-ZWNJ handling does not remove virama; Bangla digits via `str.maketrans` (Arabic-Indic digits are only handled by `float()`); `lakh`/`crore`; null-vs-0 preservation; one-to-one greedy matching.

### Corrected behaviours (defaults of `e2e_protocols`, each reproducible via flag)
D1 -> `R_NUM_REL10` (10%, only when reference >= 20); D2 -> whole-name exact gazetteer lookup, ambiguity reported not guessed, `R_GEO_AMBIG`/`R_GEO_V2LEGACY` off; D4 -> blind alignment (`align_features=v2` restores); D5 -> segment units, `geo_dedupe=False`; D6 -> strict single-number parser (`v2_numeric_parse=True` restores); D7 -> `R_CAT_SUBSET` only, stop tokens ignored (`R_CAT_OVERLAP_V2` restores); D8 -> `yield_unit` read, unit categories compared; D9 -> all aligned incl. unsupported reported, detection reported with/without `unknown`; D12 -> bootstrap for every metric. The `P3_v2_compat` preset switches the v2 behaviours back on for comparison.

## 3. The four protocols (shared schema in `12_STRICT_RELAXED_EVALUATION.csv`)
`protocol, metric, scope, value, ci_lo, ci_hi, n(articles), numerator, denominator, notes`; `V2_REPLAY` and `P3_v2_compat` rows are comparators.

| protocol | alignment | normalization | matching |
|---|---|---|---|
| P0_original | article, merged reference | none (NFC+lower) | legacy arithmetic (`evaluate_all.py`; substring partial matches, per-pair macro F1) |
| P1_strict_normalized | article, merged reference (majority type, union of fields) | unicode, digits/units, cross-language vocabulary, gazetteer keys | exact equality after normalization, no tolerance |
| P2_event_aligned_strict | event level, Hungarian, blind similarity (text overlap + lead-event prior; no scored values) | as P1 | exact equality after normalization, no relaxed rule |
| P3_relaxed | as P2 | as P2 | P2 + `R_NUM_REL10`, `R_CAT_SUBSET`, `R_GEO_DISTRICT`, `R_GEO_SKEL`; every relaxed-only acceptance carries a rule id |

### Headline (RECOMPUTED; point estimate and 95% bootstrap CI over articles, 1,000 resamples, seed 13)
| metric | P0_original | P1_strict_normalized | P2_event_aligned_strict | P3_relaxed |
|---|---|---|---|---|
| Event type: accuracy (aligned pairs; P0 legacy) | 0.772 (0.762-0.782) | 0.772 (0.762-0.781) | 0.772 (0.763-0.782) | 0.772 (0.763-0.782) |
| Event type: micro-F1 / accuracy on the 3 supported classes | n/a | 0.773 (0.763-0.782) | 0.773 (0.764-0.783) | 0.773 (0.764-0.783) |
| Event type: macro-F1 (accident, disaster, crime) | n/a | 0.805 (0.796-0.814) | 0.806 (0.796-0.815) | 0.806 (0.796-0.815) |
| Event detection recall (aligned / reference units) | n/a | 0.999 (0.998-1.000) | 0.729 (0.718-0.740) | 0.729 (0.718-0.740) |
| Event detection F1 | n/a | 0.999 (0.999-1.000) | 0.843 (0.836-0.851) | 0.843 (0.836-0.851) |
| Event detection F1, type must agree | n/a | 0.771 (0.762-0.781) | 0.651 (0.642-0.661) | 0.651 (0.642-0.661) |
| Field match rate (micro recall, 8 headline fields) | 0.132 (0.125-0.140) | 0.417 (0.409-0.425) | 0.311 (0.302-0.320) | 0.316 (0.307-0.325) |
| Field micro-F1 (8 headline fields) | n/a | 0.421 (0.414-0.429) | 0.338 (0.330-0.346) | 0.343 (0.335-0.351) |
| Relation F1 (comparable relations, micro) | 0.032 (0.029-0.035) | 0.268 (0.264-0.273) | 0.218 (0.213-0.223) | 0.231 (0.226-0.236) |
| Location F1 | 0.016 (0.014-0.019) | 0.164 (0.159-0.169) | 0.136 (0.131-0.141) | 0.155 (0.150-0.159) |
| Location precision | n/a | 0.116 (0.112-0.120) | 0.097 (0.094-0.101) | 0.111 (0.107-0.114) |
| Location recall | n/a | 0.281 (0.273-0.289) | 0.226 (0.218-0.234) | 0.257 (0.249-0.265) |
| Predicted locations per reference location | n/a | 2.427 (2.369-2.483) | 2.320 (2.264-2.372) | 2.320 (2.264-2.372) |
| Unsupported prediction rate (type unknown) | n/a | 0.111 (0.104-0.118) | 0.111 (0.104-0.118) | 0.111 (0.104-0.118) |
| Unsupported reference rate (crop_report) | n/a | 0.007 (0.005-0.009) | 0.006 (0.005-0.008) | 0.006 (0.005-0.008) |

Units differ between protocols (P0/P1: article; P2/P3: event; location: segments), so denominators are not interchangeable - see the `numerator`/`denominator` columns. P1 vs P2 differ because the predictor emits **one event per article** while 2,597 reference events (27.0% of the 9,617 silver events) are additional events beyond the first in their article in multi-event articles: P2 event recall is capped at 7,012/9,617 = 0.729 by design.

Event type per class (P2, aligned pairs, crop_report separate, RECOMPUTED):

| class | precision | recall | F1 |
|---|---|---|---|
| accident | 0.766 (0.749-0.783) | 0.856 (0.842-0.870) | 0.809 (0.797-0.821) |
| disaster | 0.840 (0.817-0.861) | 0.681 (0.655-0.705) | 0.752 (0.733-0.770) |
| crime | 0.991 (0.988-0.995) | 0.754 (0.740-0.768) | 0.857 (0.847-0.865) |
| crop_report(unsupported) | 0.441 (0.320-0.561) | 0.638 (0.500-0.767) | 0.522 (0.400-0.623) |

Per field (coverage = share of reference events carrying the field; missing rate = reference values in aligned pairs for which the prediction has no value at all):

| field | coverage | P2 P | P2 R | P2 F1 | P3 F1 | P1 F1 | missing rate (P2) |
|---|---|---|---|---|---|---|---|
| death_count | 0.393 | 0.383 | 0.162 | 0.227 | 0.228 | 0.292 | 0.514 |
| injury_count | 0.147 | 0.435 | 0.186 | 0.260 | 0.262 | 0.364 | 0.626 |
| affected_count | 0.008 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.974 |
| crime_subtype | 0.452 | 0.442 | 0.403 | 0.422 | 0.424 | 0.478 | 0.320 |
| disaster_subtype | 0.144 | 0.383 | 0.574 | 0.459 | 0.460 | 0.474 | 0.321 |
| vehicles_involved | 0.322 | 0.296 | 0.315 | 0.305 | 0.317 | 0.438 | 0.114 |
| crop_name | 0.006 | 0.130 | 0.050 | 0.072 | 0.217 | 0.077 | 0.739 |
| yield_value | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.750 |
| location | 0.918 | 0.097 | 0.226 | 0.136 | 0.155 | 0.164 | 0.013 |

Relations (only comparable relations; excluded predicted relations OCCURRED_ON, INVOLVES_PERSON, INVOLVES_ORG, ... are counted in the CSV rows `excluded_pred_relations`; head not scored):

| relation | P2 P | P2 R | P2 F1 | P3 F1 |
|---|---|---|---|---|
| OCCURRED_IN | 0.133 | 0.146 | 0.139 | 0.160 |
| INVOLVES_VEHICLE | 0.267 | 0.317 | 0.290 | 0.301 |
| HAS_CRIME_TYPE | 0.423 | 0.424 | 0.424 | 0.426 |
| HAS_DISASTER_TYPE | 0.247 | 0.598 | 0.350 | 0.350 |
| HAS_CROP | 0.009 | 0.050 | 0.016 | 0.057 |
| HAS_DEATH_COUNT | 0.268 | 0.066 | 0.106 | 0.106 |
| HAS_INJURY_COUNT | 0.389 | 0.045 | 0.080 | 0.080 |
| HAS_AFFECTED_COUNT | nan | 0.000 | nan | nan |

By reference event category:

| category | field match P2 | field match P3 | location F1 P2 | event recall (aligned/ref) |
|---|---|---|---|---|
| accident | 0.234 (0.222-0.246) | 0.240 (0.228-0.252) | 0.116 (0.109-0.123) | 0.585 (0.565-0.604) |
| disaster | 0.472 (0.451-0.494) | 0.474 (0.452-0.495) | 0.114 (0.101-0.126) | 0.934 (0.916-0.949) |
| crime | 0.403 (0.389-0.419) | 0.405 (0.392-0.421) | 0.167 (0.160-0.174) | 0.790 (0.777-0.803) |
| crop_report | 0.045 (0.000-0.105) | 0.136 (0.060-0.229) | 0.158 (0.108-0.216) | 0.770 (0.651-0.891) |

## 4. What the e2e_v2 relaxed matcher accepted that strict matching did not (RECOMPUTED, descriptive)
Replay of e2e_v2's own alignment and greedy matching; each pair accepted only by the relaxed variant is binned by the rule that must have fired. **These are rule categories, not verified errors** - only the human review can say which are wrong.

| e2e_v2 relaxed-only class | field pairs | relation pairs |
|---|---|---|
| numeric: accepted only by the +-1 absolute tolerance (reference < 10) (`num:abs1_only_ref_lt10`) | 64 | 3 |
| numeric: within 10% but reference < 20 (`num:rel10_ref_lt20`) | 2 | 2 |
| numeric: within 10%, reference >= 20 (`num:rel10`) | 6 | 1 |
| categorical: one canonical token set is a proper subset of the other (hypernym) (`cat:subset_hypernym`) | 125 | 128 |
| categorical: partial overlap, neither contains the other (e.g. different crop seasons sharing "rice") (`cat:partial_overlap_not_subset`) | 6 | 6 |
| categorical: overlap only on stop tokens (`cat:overlap_stop_tokens_only`) | 1 | 1 |
| location: both resolve unambiguously to the same district / entity, names differ (coarser level, by design) (`loc:resolved_same_district_or_entity_names_differ`) | 1,550 | 952 |
| location: accepted via consonant-skeleton resolution (`loc:skeleton`) | 227 | 166 |
| location: resolved through the single-word fallback (first resolving word of a multi-word span) (`loc:single_word_fallback`) | 1,018 | 661 |
| location: a name shared by several districts (candidate set > 1) (`loc:ambiguous_multi_candidate`) | 517 | 346 |
| **total relaxed-only pairs** | **3,516** | **2,266** |

Normalization probes (aggregate): {"numeric_parse": {"pred_str_count_values": 545, "v2_parses_strict_rejects": 3, "rejected_age_or_measure_suffix": 3}, "number_word_a_an": 0, "reference_zero_vs_null": {"injury_count_null": 8207, "affected_count_null": 9537, "death_count_null": 5834, "death_count_zero": 6}, "prediction_zero": {"affected_pred_zero": 1, "deaths_pred_zero": 4}, "unicode": {"pred_locations": 34060, "nfkc_differs_from_nfc": 28, "contains_zwj_zwnj": 1, "ref_locations": 8826}, "vocab_to_other": {"pred_crime_type_mapped_to_other": 17, "pred_disaster_type_mapped_to_other": 16}, "gazetteer_prediction_locations": {"pred_location_segments_distinct": 15032, "resolved_unique": 2340, "unresolved": 12475, "ambiguous_name_multi_district": 217, "v2_resolved_via_single_word_fallback": 602, "v2_resolved_via_skeleton": 48}}.
Sampled pairs per class (ids and raw values) are in the private directory (`v2_relaxed_only_samples.csv`).

## 5. Which protocol should be primary? (justification, not a score contest)
Recommendation: **P2_event_aligned_strict is the primary protocol; P3_relaxed is reported alongside as a labelled sensitivity analysis; P1 is the like-for-like comparison with the historical (article-level) convention; P0 is HISTORICAL only.** The ranking of the point estimates is not the criterion (P1 is the highest of the strict protocols and P3_v2_compat the highest overall).
1. *No tolerance, no guessing*: P2 contains only transformations that preserve meaning by construction (script, digits, unit, vocabulary, exact gazetteer entity). Every relaxed acceptance in P3 changes meaning in a documented way (coarser place, hypernym, +-10%); whether a human accepts that is unknown today.
2. *Right unit*: the target is events (silver has 9,617 events in 7,020 articles). P1's merged reference gives credit if *any* event in the article carries the value and compares against a majority type; P2 scores the aligned event and keeps unreachable events in the denominator.
3. *No circularity*: P2's alignment does not use the values it scores (D4).
4. *Transparency*: P3 minus P2 is exactly the set of rule-attributed acceptances, countable per rule (`relaxed_only_accepts`: R_GEO_DISTRICT 579, R_CAT_SUBSET 143, R_GEO_SKEL 142, R_NUM_REL10 6).
5. *Costs of P2*: it is strict about granularity (district vs upazila) and transliteration, and its location recall is limited by the gazetteer (83% of distinct predicted location segments do not resolve in the bundled BD.txt: 12,475 of 15,032), so location F1 is partly a gazetteer-coverage measurement.
**This choice must be confirmed by the human validation**: P2 stays primary only if the reviewed false-rejection rate of its strict rules is low (otherwise P3 rules that humans accept become part of the primary protocol) and the P3 rules each reach the pre-registered precision (`08`, section 5).

## 6. Ablation (B6, RECOMPUTED)
Base = article-level, raw strings (no unicode/number/vocabulary/gazetteer normalization), exact. "Newly accepted" / "lost" = matched (article, field, raw-pred, raw-ref) tuples present / absent compared with the reference configuration (tuple identity also changes when normalization merges duplicate raw strings, so small numbers of "lost" are bookkeeping, not failures). Columns "delta" are changes in the headline vs the reference configuration.

**6.1 Individual: base + one transformation**

| step | field match | delta | relation F1 | delta | location F1 | delta | newly accepted | lost |
|---|---|---|---|---|---|---|---|---|
| unicode_normalization | 0.091 | +0.001 | 0.026 | +0.001 | 0.024 | +0.002 | 160 | 64 |
| numeric_unit_normalization | 0.090 | +0.000 | 0.025 | +0.000 | 0.021 | +0.000 | 19 | 6 |
| cross_language_value_normalization | 0.417 | +0.327 | 0.264 | +0.239 | 0.155 | +0.134 | 13994 | 99 |
| gazetteer_matching | 0.090 | +0.000 | 0.030 | +0.005 | 0.030 | +0.009 | 360 | 10 |
| event_alignment_blind | 0.069 | -0.021 | 0.022 | -0.003 | 0.019 | -0.002 | 0 | 244 |
| relaxed_semantic_matching_corrected | 0.091 | +0.001 | 0.025 | +0.000 | 0.022 | +0.001 | 33 | 0 |

**6.2 Cumulative (order: unicode -> numeric/unit -> cross-language -> gazetteer -> event alignment -> relaxed corrected -> e2e_v2-compatible behaviours)**

| step | field match | delta | relation F1 | delta | location F1 | delta | newly accepted | lost |
|---|---|---|---|---|---|---|---|---|
| +unicode_normalization | 0.091 | +0.001 | 0.026 | +0.001 | 0.024 | +0.002 | 160 | 64 |
| +numeric_unit_normalization | 0.091 | +0.000 | 0.026 | +0.000 | 0.024 | +0.000 | 19 | 6 |
| +cross_language_value_normalization | 0.417 | +0.326 | 0.265 | +0.239 | 0.159 | +0.135 | 13919 | 51 |
| +gazetteer_matching | 0.417 | +0.000 | 0.268 | +0.003 | 0.164 | +0.005 | 191 | 5 |
| +event_alignment_blind | 0.311 | -0.106 | 0.218 | -0.050 | 0.136 | -0.028 | 4 | 2397 |
| +relaxed_semantic_matching_corrected | 0.316 | +0.005 | 0.231 | +0.013 | 0.155 | +0.019 | 865 | 0 |
| +e2e_v2_compat_rules_parse_dedupe_oracle_alignment | 0.321 | +0.005 | 0.273 | +0.043 | 0.237 | +0.082 | 3606 | 955 |

**6.3 Leave-one-out from the full corrected protocol P3**

| step | field match | delta | relation F1 | delta | location F1 | delta | newly accepted | lost |
|---|---|---|---|---|---|---|---|---|
| minus_unicode | 0.316 | +0.000 | 0.231 | -0.000 | 0.153 | -0.001 | 1 | 25 |
| minus_numeric_unit | 0.316 | -0.000 | 0.231 | -0.000 | 0.155 | +0.000 | 6 | 19 |
| minus_cross_language | 0.070 | -0.246 | 0.035 | -0.196 | 0.048 | -0.106 | 341 | 12086 |
| minus_gazetteer | 0.316 | +0.000 | 0.223 | -0.008 | 0.140 | -0.015 | 108 | 656 |
| minus_event_alignment(article_level) | 0.424 | +0.109 | 0.285 | +0.054 | 0.188 | +0.034 | 2643 | 22 |
| minus_relaxed_rules | 0.311 | -0.005 | 0.218 | -0.013 | 0.136 | -0.019 | 0 | 865 |

**6.4 Each relaxed rule alone on top of P2**

| step | field match | delta | relation F1 | delta | location F1 | delta | newly accepted | lost |
|---|---|---|---|---|---|---|---|---|
| R_NUM_REL10 | 0.311 | +0.000 | 0.218 | +0.000 | 0.136 | +0.000 | 6 | 0 |
| R_NUM_V2TOL | 0.317 | +0.006 | 0.219 | +0.000 | 0.136 | +0.000 | 98 | 0 |
| R_CAT_SUBSET | 0.316 | +0.004 | 0.221 | +0.002 | 0.136 | +0.000 | 143 | 0 |
| R_CAT_OVERLAP_V2 | 0.316 | +0.005 | 0.221 | +0.003 | 0.136 | +0.000 | 155 | 0 |
| R_GEO_DISTRICT | 0.311 | +0.000 | 0.226 | +0.008 | 0.151 | +0.015 | 576 | 0 |
| R_GEO_SKEL | 0.311 | +0.000 | 0.221 | +0.002 | 0.140 | +0.004 | 154 | 0 |
| R_GEO_AMBIG | 0.311 | +0.000 | 0.227 | +0.008 | 0.151 | +0.015 | 586 | 0 |
| R_GEO_V2LEGACY | 0.311 | +0.000 | 0.263 | +0.045 | 0.225 | +0.089 | 3216 | 0 |

**6.5 Alignment similarity**

| step | field match | delta | relation F1 | delta | location F1 | delta | newly accepted | lost |
|---|---|---|---|---|---|---|---|---|
| v2_similarity_uses_scored_values(oracle-like) | 0.312 | +0.001 | 0.218 | +0.000 | 0.140 | +0.004 | 672 | 588 |

Reading: (i) cross-language vocabulary is the one transformation that matters in aggregate (individual +0.33 field match; without it P3 falls to 0.07); (ii) event alignment reduces scores because the predictor emits one event per article (the merged reference lets any event match); (iii) relaxed corrected rules add +0.005 field / +0.013 relation / +0.019 location, whereas switching on the e2e_v2-only behaviours adds a further +0.082 location F1 (R_GEO_V2LEGACY alone +0.089, +3,216 matches) - i.e. the e2e_v2 location headline depends on exactly the rules flagged in D2; (iv) unicode and numeric/unit normalizations are individually near-zero in aggregate on this prediction set, but they are correctness fixes, not score levers.
Stratified samples of newly accepted cases per transformation: `ablation_newly_accepted_sample_PUBLIC.csv` (<= 40 per transformation, stratified by field x rule; opaque article hash, rule id, canonical vocabulary tokens / numbers / gazetteer labels only, free text masked) and the private file with raw strings and ids for manual inspection (`ablation_newly_accepted_sample_PRIVATE.csv`, private dir).

## 7. Evidence status of results in this report
| item | status |
|---|---|
| P0 numbers (0.772/0.132/0.032/0.016) | RECOMPUTED + reproduces historical files |
| P1, P2 strict numbers and CIs | RECOMPUTED; PROVISIONAL as measures of extraction quality (silver agreement; normalization tables not human-validated) |
| P3 relaxed numbers, rule counts | RECOMPUTED; PROVISIONAL (relaxed rules not human-validated) |
| e2e_v2 replay / `P3_v2_compat` | RECOMPUTED; known to include defects D1, D2, D6, D7 |
| defect catalogue | VERIFIED by synthetic reproducing tests (behaviour) + RECOMPUTED magnitudes |
| human validation of the evaluator | PLANNED (`AWAITING_HUMAN_VALIDATION`) |
| validator statistics code | SYNTHETIC tests only; not applied to any human data |

## 8. Interpretation limits
* Silver = LLM labels: protocol scores are agreement with the teacher; teacher errors and the model's errors are not separable until the review (`IRL` vs `IMP`) or Gold-300 exists.
* The gazetteer is the bundled GeoNames BD.txt (few Bengali alternates + a 90-entry map): strict location scores are bounded by its coverage.
* Single-event prediction per article caps event recall at 0.729; the evaluation set has no non-event articles (no detection precision).
* Relation and field scores are not independent (relations re-use the field tails).
* CIs are over articles (sampling variability only); they do not include evaluator-rule uncertainty, and they treat the 7,012 articles as the population.
* A higher or lower number under another protocol is a measurement difference, not a model change; do not compare across protocols as progress.

## 9. Reproduce
```bash
export R=<intake root>   # holds artifacts/generic/sample_extracted_events.jsonl and data/staging (PRIVATE)
python -m ml.evaluation.e2e_protocols --predictions $R/artifacts/generic/sample_extracted_events.jsonl --silver $R/data/staging --out research_reports/preprint_v0.3 --bootstrap 1000 --seed 13
python -m ml.evaluation.evaluator_ablation --predictions ... --silver ... --out research_reports/preprint_v0.3 --private-dir <private>/evaluator_review
python -m ml.evaluation.audit_e2e_v2 --predictions ... --silver ... --out research_reports/preprint_v0.3/_agent_notes/evaluator_audit_real.json --private-dir <private>/evaluator_review
python -m pytest tests/test_e2e_protocols.py tests/test_validate_evaluator.py tests/test_e2e_v2.py -q
```
