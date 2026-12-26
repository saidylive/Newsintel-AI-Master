# Source / language / temporal hold-out experiments (v0.4)

Relevance and event-type only. All designs use the SAME grouped article universe as the joint split (exact + near-duplicate + id-suffix + incident + shared-evidence-sentence groups). Hold-out members are fixed by the design; pool (train/valid) articles that share a group with any hold-out article are DROPPED (counts below), so no group straddles train/valid and test. Train/valid = grouped stratified split of the pool (8:1). Seed 13. Private files: `<private>/splits_joint/holdouts/<design>/{relevance,event_type}/{train,valid,test}.jsonl`; manifests (ids only, sha256): `manifests/holdout_<design>_manifest.json`.

**Reading rules.** These are CPU baselines (keyword rule; TF-IDF + logistic regression), NOT the XLM-R models. Labels are silver (LLM teacher). Thresholds are chosen on valid only; test is scored once. CIs: percentile bootstrap, 1,000 draws, seed 13, resampling article groups of the test set. A hold-out changes several things at once (source, language, era, class prevalence); none of the designs isolates a single factor.

> **H3 is confounded.** Era, language and source are almost perfectly entangled in this corpus (cross-tabulation below): every pre-2020 article except a handful is Bengali (bdnews24 2007-2009; bdpratidin 2017-2020), and every article after 2020 is English (thedailystar / thefinancialexpress / unknown). The only same-source temporal contrast is bdpratidin 2020 (test) vs bdpratidin 2017-2019 (train). A score drop in H3 therefore cannot be attributed to time alone.

## H1 source hold-out (`H1_source`)

test = all bdnews24 articles (Bengali, 2007-2019); train/valid = other sources.

- sizes (relevance): train 6878, valid 860, test 3495
- dropped: pool_member_of_group_with_holdout_member: 7 (groups straddling pool/hold-out: 4; pool rows dropped: 7)

Class balance (relevance partition):

| partition | n | relevant | relevant rate | languages | sources |
|---|---|---|---|---|---|
| train | 6878 | 4078 | 0.593 | {'en': 2298, 'bn': 4580} | {'thedailystar': 1490, 'thefinancialexpress': 536, 'unknown': 257, 'newagebd': 15, 'bdpratidin': 4580} |
| valid | 860 | 510 | 0.593 | {'en': 287, 'bn': 573} | {'thedailystar': 183, 'thefinancialexpress': 72, 'unknown': 29, 'newagebd': 3, 'bdpratidin': 573} |
| test | 3495 | 2889 | 0.827 | {'bn': 3495} | {'bdnews24': 3495} |

Partition x source:

| | bdnews24 | bdpratidin | newagebd | thedailystar | thefinancialexpress | unknown |
|---|---|---|---|---|---|---|
| dropped | 0 | 7 | 0 | 0 | 0 | 0 |
| test | 3495 | 0 | 0 | 0 | 0 | 0 |
| train | 0 | 4580 | 15 | 1490 | 536 | 257 |
| valid | 0 | 573 | 3 | 183 | 72 | 29 |

Partition x language:

| | bn | en |
|---|---|---|
| dropped | 7 | 0 |
| test | 3495 | 0 |
| train | 4580 | 2298 |
| valid | 573 | 287 |

## H2 language/source hold-out (`H2_language_source`)

test = all English sources (thedailystar, thefinancialexpress, newagebd, unknown); train/valid = Bengali sources (bdnews24, bdpratidin) + any non-listed source.

- sizes (relevance): train 7693, valid 961, test 2585
- dropped: pool_member_of_group_with_holdout_member: 1 (groups straddling pool/hold-out: 1; pool rows dropped: 1)

Class balance (relevance partition):

| partition | n | relevant | relevant rate | languages | sources |
|---|---|---|---|---|---|
| train | 7693 | 6022 | 0.783 | {'bn': 7693} | {'bdpratidin': 4586, 'bdnews24': 3107} |
| valid | 961 | 752 | 0.783 | {'bn': 961} | {'bdpratidin': 573, 'bdnews24': 388} |
| test | 2585 | 709 | 0.274 | {'en': 2585} | {'thedailystar': 1673, 'thefinancialexpress': 608, 'unknown': 286, 'newagebd': 18} |

Partition x source:

| | bdnews24 | bdpratidin | newagebd | thedailystar | thefinancialexpress | unknown |
|---|---|---|---|---|---|---|
| dropped | 0 | 1 | 0 | 0 | 0 | 0 |
| test | 0 | 0 | 18 | 1673 | 608 | 286 |
| train | 3107 | 4586 | 0 | 0 | 0 | 0 |
| valid | 388 | 573 | 0 | 0 | 0 | 0 |

Partition x language:

| | bn | en |
|---|---|---|
| dropped | 1 | 0 |
| test | 0 | 2585 |
| train | 7693 | 0 |
| valid | 961 | 0 |

## H3 temporal hold-out (`H3_temporal`)

train/valid published <= 2019-12-31, test >= 2020-01-01. ERA, LANGUAGE AND SOURCE ARE CONFOUNDED (see crosstabs): a drop in test score cannot be attributed to time alone.

- sizes (relevance): train 6839, valid 855, test 3364
- dropped: pool_member_of_group_with_holdout_member: 40, unknown_publication_date: 142 (groups straddling pool/hold-out: 28; pool rows dropped: 40)

Class balance (relevance partition):

| partition | n | relevant | relevant rate | languages | sources |
|---|---|---|---|---|---|
| train | 6839 | 5201 | 0.760 | {'en': 279, 'bn': 6560} | {'thedailystar': 20, 'thefinancialexpress': 176, 'unknown': 83, 'bdpratidin': 3467, 'bdnews24': 3093} |
| valid | 855 | 650 | 0.760 | {'en': 35, 'bn': 820} | {'thefinancialexpress': 24, 'unknown': 10, 'thedailystar': 1, 'bdpratidin': 422, 'bdnews24': 398} |
| test | 3364 | 1534 | 0.456 | {'en': 2129, 'bn': 1235} | {'thedailystar': 1540, 'thefinancialexpress': 396, 'unknown': 193, 'bdpratidin': 1235} |

Partition x source:

| | bdnews24 | bdpratidin | newagebd | thedailystar | thefinancialexpress | unknown |
|---|---|---|---|---|---|---|
| dropped | 4 | 36 | 18 | 112 | 12 | 0 |
| test | 0 | 1235 | 0 | 1540 | 396 | 193 |
| train | 3093 | 3467 | 0 | 20 | 176 | 83 |
| valid | 398 | 422 | 0 | 1 | 24 | 10 |

Partition x language:

| | bn | en |
|---|---|---|
| dropped | 40 | 142 |
| test | 1235 | 2129 |
| train | 6560 | 279 |
| valid | 820 | 35 |

**Year x language (all articles):**

| | bn | en |
|---|---|---|
| 2007 | 1327 | 0 |
| 2008 | 1538 | 0 |
| 2009 | 630 | 0 |
| 2015 | 0 | 2 |
| 2017 | 101 | 58 |
| 2018 | 1814 | 177 |
| 2019 | 2010 | 77 |
| 2020 | 1235 | 60 |
| 2021 | 0 | 94 |
| 2022 | 0 | 472 |
| 2023 | 0 | 445 |
| 2024 | 0 | 899 |
| 2025 | 0 | 159 |
| NA | 0 | 142 |

**Year x source (all articles):**

| | bdnews24 | bdpratidin | newagebd | thedailystar | thefinancialexpress | unknown |
|---|---|---|---|---|---|---|
| 2007 | 1327 | 0 | 0 | 0 | 0 | 0 |
| 2008 | 1538 | 0 | 0 | 0 | 0 | 0 |
| 2009 | 630 | 0 | 0 | 0 | 0 | 0 |
| 2015 | 0 | 0 | 0 | 2 | 0 | 0 |
| 2017 | 0 | 101 | 0 | 4 | 40 | 14 |
| 2018 | 0 | 1814 | 0 | 12 | 95 | 70 |
| 2019 | 0 | 2010 | 0 | 3 | 65 | 9 |
| 2020 | 0 | 1235 | 0 | 5 | 48 | 7 |
| 2021 | 0 | 0 | 0 | 1 | 43 | 50 |
| 2022 | 0 | 0 | 0 | 180 | 156 | 136 |
| 2023 | 0 | 0 | 0 | 399 | 46 | 0 |
| 2024 | 0 | 0 | 0 | 836 | 63 | 0 |
| 2025 | 0 | 0 | 0 | 119 | 40 | 0 |
| NA | 0 | 0 | 18 | 112 | 12 | 0 |

## Baseline results (test; point [95% CI])

Relevance = F1 of the positive class; event type = macro-F1 over accident/disaster/crime (types with no test positive in the slice are skipped). `joint_random` = the joint grouped random split (same code path).

| design | task | model | slice | n test | positives | metric | value [95% CI] | precision | recall |
|---|---|---|---|---|---|---|---|---|---|
| joint_random | event_type | keyword_rule | all | 1118 | 742 | macro_F1 | 0.755 [0.727, 0.782] |  |  |
| joint_random | event_type | keyword_rule | bn | 860 | 673 | macro_F1 | 0.819 [0.792, 0.845] |  |  |
| joint_random | event_type | keyword_rule | en | 258 | 69 | macro_F1 | 0.440 [0.356, 0.507] |  |  |
| joint_random | event_type | tfidf_lr | all | 1118 | 742 | macro_F1 | 0.857 [0.836, 0.876] |  |  |
| joint_random | event_type | tfidf_lr | bn | 860 | 673 | macro_F1 | 0.876 [0.855, 0.895] |  |  |
| joint_random | event_type | tfidf_lr | en | 258 | 69 | macro_F1 | 0.637 [0.511, 0.738] |  |  |
| joint_random | relevance | keyword_rule | all | 1123 | 747 | F1 | 0.818 [0.796, 0.835] | 0.704 | 0.975 |
| joint_random | relevance | keyword_rule | bn | 865 | 678 | F1 | 0.872 [0.854, 0.889] | 0.789 | 0.974 |
| joint_random | relevance | keyword_rule | en | 258 | 69 | F1 | 0.509 [0.432, 0.581] | 0.343 | 0.986 |
| joint_random | relevance | tfidf_lr | all | 1123 | 747 | F1 | 0.905 [0.888, 0.920] | 0.895 | 0.916 |
| joint_random | relevance | tfidf_lr | bn | 865 | 678 | F1 | 0.923 [0.908, 0.937] | 0.899 | 0.948 |
| joint_random | relevance | tfidf_lr | en | 258 | 69 | F1 | 0.695 [0.587, 0.782] | 0.837 | 0.594 |
| H1_source | event_type | keyword_rule | all | 3485 | 2879 | macro_F1 | 0.839 [0.827, 0.851] |  |  |
| H1_source | event_type | keyword_rule | bn | 3485 | 2879 | macro_F1 | 0.839 [0.827, 0.851] |  |  |
| H1_source | event_type | tfidf_lr | all | 3485 | 2879 | macro_F1 | 0.853 [0.841, 0.863] |  |  |
| H1_source | event_type | tfidf_lr | bn | 3485 | 2879 | macro_F1 | 0.853 [0.841, 0.863] |  |  |
| H1_source | relevance | keyword_rule | all | 3495 | 2889 | F1 | 0.902 [0.894, 0.909] | 0.826 | 0.992 |
| H1_source | relevance | keyword_rule | bn | 3495 | 2889 | F1 | 0.902 [0.894, 0.909] | 0.826 | 0.992 |
| H1_source | relevance | tfidf_lr | all | 3495 | 2889 | F1 | 0.932 [0.925, 0.938] | 0.898 | 0.969 |
| H1_source | relevance | tfidf_lr | bn | 3495 | 2889 | F1 | 0.932 [0.925, 0.938] | 0.898 | 0.969 |
| H2_language_source | event_type | keyword_rule | all | 2578 | 702 | macro_F1 | 0.448 [0.421, 0.473] |  |  |
| H2_language_source | event_type | keyword_rule | en | 2578 | 702 | macro_F1 | 0.448 [0.421, 0.473] |  |  |
| H2_language_source | event_type | tfidf_lr | all | 2578 | 702 | macro_F1 | 0.000 [0.000, 0.000] |  |  |
| H2_language_source | event_type | tfidf_lr | en | 2578 | 702 | macro_F1 | 0.000 [0.000, 0.000] |  |  |
| H2_language_source | relevance | keyword_rule | all | 2585 | 709 | F1 | 0.521 [0.496, 0.544] | 0.354 | 0.983 |
| H2_language_source | relevance | keyword_rule | en | 2585 | 709 | F1 | 0.521 [0.496, 0.544] | 0.354 | 0.983 |
| H2_language_source | relevance | tfidf_lr | all | 2585 | 709 | F1 | 0.430 [0.407, 0.453] | 0.274 | 1.000 |
| H2_language_source | relevance | tfidf_lr | en | 2585 | 709 | F1 | 0.430 [0.407, 0.453] | 0.274 | 1.000 |
| H3_temporal | event_type | keyword_rule | all | 3332 | 1502 | macro_F1 | 0.636 [0.618, 0.656] |  |  |
| H3_temporal | event_type | keyword_rule | bn | 1209 | 953 | macro_F1 | 0.825 [0.802, 0.846] |  |  |
| H3_temporal | event_type | keyword_rule | en | 2123 | 549 | macro_F1 | 0.466 [0.436, 0.494] |  |  |
| H3_temporal | event_type | tfidf_lr | all | 3332 | 1502 | macro_F1 | 0.684 [0.659, 0.707] |  |  |
| H3_temporal | event_type | tfidf_lr | bn | 1209 | 953 | macro_F1 | 0.879 [0.860, 0.897] |  |  |
| H3_temporal | event_type | tfidf_lr | en | 2123 | 549 | macro_F1 | 0.165 [0.143, 0.184] |  |  |
| H3_temporal | relevance | keyword_rule | all | 3364 | 1534 | F1 | 0.696 [0.680, 0.712] | 0.546 | 0.960 |
| H3_temporal | relevance | keyword_rule | bn | 1235 | 979 | F1 | 0.864 [0.850, 0.879] | 0.793 | 0.950 |
| H3_temporal | relevance | keyword_rule | en | 2129 | 555 | F1 | 0.522 [0.495, 0.550] | 0.356 | 0.978 |
| H3_temporal | relevance | tfidf_lr | all | 3364 | 1534 | F1 | 0.701 [0.678, 0.722] | 0.969 | 0.549 |
| H3_temporal | relevance | tfidf_lr | bn | 1235 | 979 | F1 | 0.878 [0.861, 0.894] | 0.970 | 0.802 |
| H3_temporal | relevance | tfidf_lr | en | 2129 | 555 | F1 | 0.185 [0.143, 0.230] | 0.950 | 0.103 |

Per-type F1 rows (accident / disaster / crime) are in `holdout_baselines.csv` (`task = event_type:<type>`).

### Notes on the numbers

- H2: the TF-IDF model is trained on Bengali text only and tested on English text; vocabularies are disjoint, so its scores reflect the failure of a monolingual lexical model, not task difficulty. The multilingual XLM-R result is the informative one and is BLOCKED.
- Prevalence differs strongly between designs (see class-balance tables); F1 of the positive class moves with prevalence and is not comparable across designs without that context.
- Keyword-rule scores use regexes written for these event types and EN+BN keywords; they are not tuned on any split.

## XLM-R on the hold-outs: BLOCKED (needs a GPU)

Status: **BLOCKED**. No GPU in this environment, and there is currently no training entry point that reads the relevance / event-type jsonl split files: `ml/training/retrain_v3.py` supports `--task ner|re` only, and `train_event_detector.py` / `train_event_classifier.py` build their own lineage-A split internally. Running XLM-R on H1-H3 therefore also needs a new (not yet written) `--task relevance|event_type` path that takes these split directories (owner decision, see report).

Commands the Colab kit would run once that entry point exists (placeholders `$R` = source root, `$P` = private dir, `$M` = manifest dir):

```bash
python -m ml.data_splits.joint_cli materialize --source-root $R --manifest-dir $M --private-dir $P   # verifies sha256
for D in H1_source H2_language_source H3_temporal; do
  python -m ml.training.retrain_v3 --task relevance  --splits $P/holdouts/$D/relevance  --out $OUT/$D/relevance   # TO BE ADDED
  python -m ml.training.retrain_v3 --task event_type --splits $P/holdouts/$D/event_type --out $OUT/$D/event_type  # TO BE ADDED
done
python -m ml.data_splits.joint_cli baselines --source-root $R --private-dir $P --out-csv holdout_baselines.csv   # CPU baselines (this report)
```
