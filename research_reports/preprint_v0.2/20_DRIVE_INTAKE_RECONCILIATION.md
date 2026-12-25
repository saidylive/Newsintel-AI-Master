# 20 — Drive intake: what the `reports/generic` folder resolved (added after the static audit)

> **Superseded in part by `22_ROOT_FOLDER_INTAKE.md`:** the lineage question (now: lineage A), the event-type negatives statement, the single-sentence evidence claim, the benchmark/compute status and the end-to-end interpretation (§5 here is a lower-bound characterisation; §7 of `09` has the real-data corrected evaluation).

**Input.** The author shared the Drive folder `reports/generic` (public link). 19 files were found; 11 small files (metrics JSON/CSV, funnel, benchmark, download report) and 8 larger files (`evidence_test_predictions.parquet`, `ner_test_predictions.jsonl`, three error CSVs, three confusion-matrix PNGs) were downloaded into an isolated scratch directory **outside the repository and outside this package** (they contain article text snippets). Only aggregate tables derived from them are in `drive_results/`. Recomputation script: `_build/analyze_drive_intake.py` (run with `python -I`). Not available in the folder: model weights/configs, split files, `llm_calls.jsonl`, pipeline parquets, training logs, ONNX bundles — see `17`.

New status vocabulary used below: **VERIFIED-FILE** = value read from a Drive report file; **RECOMPUTED** = recalculated by this audit from raw predictions/confusion counts and equal to the report within rounding.

## 1. The six v0.1 headline values are now confirmed at 4 d.p. (VERIFIED-FILE)

| v0.1 value | Drive file field | Exact value in file | Independent check |
|---|---|---|---|
| Relevance F1 0.9166 | `relevance_metrics.json: f1` | 0.916614 (P 0.874848, R 0.962567, ROC-AUC 0.957097, PR-AUC 0.978104, threshold 0.098166) | **RECOMPUTED** from `relevance_confusion.png` counts (TP 720, FP 103, FN 28, TN 273; n = 1,124): P 0.8748, R 0.9626, F1 0.9166 |
| Event-type macro-F1 0.8841 | `event_type_metrics.json: macro_f1` | 0.884117 (micro 0.896954; is-event P/R/F1 0.9014/0.9596/0.9296; thresholds 0.675/0.75/0.55) | no raw predictions supplied |
| Evidence pooled F1 0.6865 | `evidence_metrics.json: classification.f1` | 0.686507 (ROC-AUC 0.894243, PR-AUC 0.782038) | **RECOMPUTED** from `evidence_test_predictions.parquet` (n = 13,469): F1 0.6865, P 0.5927, R 0.8155, ROC-AUC 0.8942, PR-AUC 0.7820 |
| Evidence in-domain F1 0.5961 | `newsintel_slice.f1` | 0.596 (n = 7,555; P 0.490, R 0.761, ROC-AUC 0.812; bn-F1 0.588) | **RECOMPUTED**: newsintel F1 0.5961, bn 0.5879/0.5881, ROC-AUC 0.8121 |
| NER exact-span F1 0.8407 | `ner_test_metrics.json: overall_f1` | 0.840719 (P 0.825966, R 0.856008, token-acc 0.944144) | per-class CSV support sums to 8,688 entities; weighted-F1 of the per-class CSV = 0.8412 (consistent); sample recompute in §4 |
| RE macro-F1 0.7820 | `re_test_metrics.json: macro_f1` | 0.781960 (accuracy 0.939303) | **RECOMPUTED** mean of 14 per-class F1s in `re_per_relation_metrics.csv` = 0.7820; support 12,373 |

End-to-end file `e2e_eval_summary.json` (VERIFIED-FILE): 7,012 aligned pairs; event-type accuracy 0.772; location exact F1 0.016 and **partial 0.054**; relation F1 0.032; field exact-match 0.132.

## 2. Open questions closed

| Earlier status | Resolution |
|---|---|
| "38,120 downstream records" MISSING | **Resolved.** It is the output of **Stage 4 (event-type)** of the *student* pipeline run (`pipeline_funnel.json`): 46,107 prefiltered (3 duplicate `article_id`s removed — also confirms the 46,110 → 46,107 gap) → 39,346 pass the relevance gate (**85.3%**) → **38,120** receive an event type (96.9% of the gate output; 82.7% of the prefiltered set). It is a student-model count, not a teacher/silver count. |
| Published relevance/event-type config conflict (code: 5 ep, bs 64, lr 3e-5 vs doc: 3 ep, lr 2e-5) | **Resolved in favour of the documentation.** The `config` blocks stored with the metrics show the published runs used relevance: **3 epochs, batch 16, lr 2e-5, fp16, max_len 256, seed 13, recall floor 0.97**; event-type: **3 epochs, batch 16, lr 2e-5, max_len 256, `pos_weight_cap` 10, seed 13**. The repo's current script defaults (5 ep / bs 64 / lr 3e-5 / bf16) are *not* what produced the published numbers. Evidence: 5 ep (early-stopping patience 2), bs 256, lr 5e-5, warmup 0.06, len 192, bf16, balance_sources — matches code. NER and RE: 2 ep, bs 16, lr 2e-5, len 256, export_onnx — match code. |
| Auxiliary dataset counts MISSING | **Downloaded counts** (`01_dataset_download_report.csv`): WikiANN bn 12,000 / en 40,000; MultiCoNER bn 30,077 / en 267,632 (first attempt "unavailable", retried OK); Re-DocRED 4,053; SemEval-2010 T8 10,717; plain DocRED unavailable; 12 Wikidata seed entities. *Used* counts remain unknown (see §4: MultiCoNER is absent from a 1,000-row NER test sample ⇒ INFERRED unused). |
| RE per-class gaps (7 undocumented relations) | `re_per_relation_metrics.csv` has **14 relations with test support**; 5 of 19 have **zero test support** (INVOLVES_PERSON, HAS_DAMAGE_COUNT, HAS_AFFECTED_COUNT, ARRESTED_BY, ALIAS_OF). New rows: HAS_INJURY_COUNT F1 0.950 (n=19), REPORTED_BY 0.842 (n=48). The macro-F1 is therefore a mean over **14 classes**, 2 of them zero-F1 starved (HAS_CROP n=2, HAS_PRODUCTION_AMOUNT n=1), one the easy majority class. Macro-F1 excluding `NO_RELATION` = 0.769. |
| Relevance test size / lineage | The lineage-A test set has **n = 1,124** (66.5% positive; ⇒ ≈ 11.2k rows at 80/10/10, i.e. Pass-1 rows only with **no random easy negatives**). The Aug-11 INT8 rescoring used **4,038** rows (20,188-row set including 10,000 random negatives). They are **different datasets**; their F1s (0.9166 @0.098 vs 0.9074 @0.81) must not be compared or merged. This strengthens the audit concern that the HEAD rescoring is not the evaluation of the published bundle's held-out split. |
| Compute | `pipeline_funnel.json` supplies real stage timings (§5). `inference_benchmark.json` contains **only** `{"pytorch_cpu_ms": 166.2}` — no batch size, sequence length, model, hardware, repetitions or ONNX figure: HISTORICAL, unusable as a benchmark. ONNX INT8 latency/throughput/memory remain MISSING. |

Still unresolved: ≈758,000 articles (no origin); which lineage the *published* HF bundles correspond to for evidence/event-type (the relevance, evidence, NER and RE metric files fit lineage A and the 1,124/13,469 test sets); the 0.9587 vs 0.8841 event-type conflict (the HEAD number is on a different dataset); teacher mix details; Gold labels.

## 3. New real-data findings on the evidence selector (RECOMPUTED; `drive_results/evidence_recomputed_*.csv`)

Test set = 13,469 sentence rows: newsintel 7,555 (56.1%), RE-DocRED 2,713, FEVER 1,840, HotpotQA 1,361; language en 7,230 / bn 6,239; gold positive 3,578 (26.6%; newsintel 27.1%). `pred = prob ≥ 0.5` exactly (verified).

| Slice | n | P | R | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ALL (pooled) | 13,469 | 0.593 | 0.816 | **0.687** | 0.894 |
| FEVER | 1,840 | 0.913 | 0.935 | 0.924 | 0.989 |
| HotpotQA | 1,361 | 0.724 | 0.815 | 0.767 | 0.937 |
| Re-DocRED | 2,713 | 0.734 | 0.893 | 0.806 | 0.957 |
| **newsintel (domain)** | 7,555 | 0.490 | 0.761 | **0.596** | 0.812 |
| newsintel, English | 1,318 | 0.554 | 0.761 | 0.642 | 0.868 |
| newsintel, **Bengali** | 6,237 | 0.479 | 0.761 | **0.588** | 0.800 |
| target type EVENT | 6,443 | 0.476 | 0.746 | 0.581 | 0.792 |

* Ranking: public-source recall@1 recomputed exactly (FEVER 0.980, HotpotQA 0.930, Re-DocRED 0.962). **News-domain ranking (reported R@1 0.811, MRR 0.889) cannot be recomputed**: the predictions file has no article identifier, so the (article × target) ranking unit is not recoverable.
* The in-domain test slice is **82.6% Bengali** (6,237/7,555), so "in-domain F1 0.596" is essentially a *Bengali* number; English news-domain F1 is 0.642 on n=1,318. Precision on news is below 0.5: the model over-selects (≈1.55 predicted positives per gold positive).
* Blended pooled F1 0.687 is the average of a 0.92 (FEVER) and a 0.59 (news) population: **do not report it as a domain metric.**

## 4. New real-data findings on NER (RECOMPUTED on a 1,000-sentence sample; `ner_recomputed_sample.csv`)

`ner_test_predictions.jsonl` has **1,000** sentences (of an unknown-size test set; sampling method unknown). Entity-level (conlleval-style) micro scores on this sample: P 0.814, R 0.849, **F1 0.831** (full-test reported 0.8407: consistent), token-acc 0.940.

Composition (VERIFIED from `source`): WikiANN 821 (82.1%: `wikiann_train` 472, `wikiann_validation` 179, `wikiann_test` 170), `newsintel_silver` 132 (13.2%), `weak_dict` 47 (4.7%), MultiCoNER 0. Language: en 803, **bn 197 (19.7%)**, and only **2** of the 197 Bengali sentences come from news-domain sources.

| Slice | sentences | gold entities | F1 |
|---|---:|---:|---:|
| all (sample) | 1,000 | 1,382 | 0.831 |
| WikiANN (all) | 821 | 1,080 | ≈ 0.83–0.85 per split |
| **newsintel_silver** | 132 | 246 | **0.791** (P 0.743, R 0.846) |
| weak_dict (rule-labelled) | 47 | 56 | 0.924 |
| English | 803 | 1,164 | 0.818 |
| Bengali | 197 | 218 | 0.904 |
| news-domain Bengali | 2 | 2 | n/a (0.40 on 2 entities) |

Consequences: (i) the headline NER F1 is **mostly an encyclopaedic (WikiANN) score**; (ii) the Bengali NER score of 0.90 is on Wikipedia text — **Bengali news NER is essentially unevaluated** (2 sentences in the sample); (iii) on the news-domain silver slice F1 is ≈ 0.79 (n = 246 entities: wide CI), with LOCATION F1 0.63 (n = 75) and DATE 0.54 (n = 15) in this sample, well below the reported full-test 0.82/0.55; (iv) the test partition contains rows labelled `wikiann_train`, `wikiann_validation` and `wikiann_test`: WikiANN's original splits were **pooled and reshuffled** (confirms `prepare_ner_dataset.py:416-430`), so train/test overlap through WikiANN's known near-duplicate sentences is plausible (NEEDS_DATA to size); (v) `weak_dict` rows are labelled by the same dictionary rules the pipeline also applies, so their 0.92 measures rule recovery. Caveat: n=1,000 sample; per-type counts are small; confidence intervals not computed.

## 5. End-to-end error files confirm the evaluator-artefact diagnosis (aggregates only; `drive_results/e2e_*.csv`)

Error files cover 6,298 (fields), 6,400 (locations) and 6,991 (relations) distinct events of the 7,012 pairs: errors are nearly universal.

| Metric | Real-data observation | Reading |
|---|---|---|
| Field exact-match 0.132 | 7,247 field errors ⇒ ≈ 8,350 field comparisons, ≈ 1,100 hits (INFERRED from 0.132). Of the errors: **gold always Latin-script (English)**; prediction is **Bengali-script in 3,042 (42.0%)** (crime_type 2,148; disaster_type 761; deaths 112; injuries 12; crop 9), **missing/None in 3,579 (49.4%)**, Latin-vs-Latin only 626 (8.6%). Missing-prediction share by field: affected 97.7%, injuries 90.0%, crop 77.1%, deaths 68.7%, production 75%, disaster_type 34.5%, crime_type 33.0%. | Confirms cross-language comparison (C) and shows **count fields are rarely extracted at all** (a genuine extraction/recall gap, not only an evaluator artefact). 11.1% of field errors are on events typed `unknown`. |
| Location F1 0.016 (partial 0.054) | 39,016 location error rows: 8,195 misses + 30,821 spurious. **Gold Latin-script vs prediction Bengali-script in 36,705 rows (94.1%)** (misses 7,947 of 8,195; spurious 28,758 of 30,821). Spurious ≫ missed: the predictor lists every LOCATION span in the article. | Script mismatch and over-generation explain essentially the entire score: confirmed on real data. Partial F1 0.054 is still tiny because of granularity (gold = one composite string). |
| Relation F1 0.032 | 70,527 relation error rows: top spurious OCCURRED_IN 15,557 and OCCURRED_ON 8,946, INVOLVES_VEHICLE 6,050, HAS_CRIME_TYPE 5,410; top misses OCCURRED_IN 8,209, OCCURRED_ON 6,948, HAS_CRIME_TYPE 3,827, INVOLVES_VEHICLE 3,777, **HAS_DEATH_COUNT 2,739, HAS_INJURY_COUNT 1,359** | count relations are **always missed** (predictor cannot emit them), entity-typed relations are over-generated with surface-form tails: confirmed. |

Therefore: the old 0.132/0.032/0.016 are **not** a fair estimate of extraction quality (cross-language comparison + over-generation + unemittable relations), **and** there is a real recall problem for numeric fields. `e2e_v2` on the full prediction/silver pair files is still needed to apportion the two.

## 6. Computational facts (VERIFIED-FILE, `pipeline_funnel.json`, device NVIDIA L4)

| Stage | n_in → n_out | seconds | rows/s | GPU GB | note |
|---|---|---:|---:|---:|---|
| 0 raw ingest | – → 713,239 | 40.1 | 17,802 | 0 | cached parquet load |
| 1 clean+dedup | 713,239 → 685,214 | 38.9 | 17,593 | 0 | cached |
| 2 prefilter | 685,214 → 46,107 | 5.9 | 7,818 | 0 | cached; 3 duplicate ids removed |
| 3 relevance gate | 46,107 → 39,346 | 2.5 | 15,607 | 0 | **cached** scores |
| 4 event type | 39,346 → 38,120 | 2.0 | 19,309 | 0 | **cached** scores |
| 5 evidence selection | 38,120 → 38,120 (1,573,290 pairs → 394,763 rows) | **913.5** | 41.7 articles/s | 4.14 | computed |
| 6 extraction (NER→RE→KG→JSON) | 38,120 → 38,120 | **1,711.1** | 22.3 articles/s | 5.12 | computed |
| total | | 2,714.0 | | | |

Stages 0–4 were served from cache, so their times are load times, not model compute. The two computed GPU stages take 2,624.6 s for 38,120 articles = **14.5 articles/s** on one L4 (PyTorch path, batch sizes evidence 384 / NER 192 / RE 384; seed 0; top-k 3; ≤ 40 sentences per article). The student gate flags 85.3% of prefiltered articles (teacher event rate on classified articles: 65.9%) — consistent with a recall-first threshold (relevance test: specificity 0.726, 73.2% of test rows flagged), and it means the gate is **not** a strong filter.

## 7. What changed in the claims you may make

* All six v0.1 numbers are now supportable **as silver-agreement results of lineage A with the stated test sets** (n=1,124 relevance; 13,469 evidence / 7,555 news-domain; 12,373 RE pairs; 8,688 NER entities).
* They must be qualified: NER ≈ 82% WikiANN, Bengali news NER unevaluated; evidence in-domain F1 is mostly Bengali and < 0.6; RE macro-F1 averages 14 classes incl. two starved ones; relevance test set contains only Pass-1 articles.
* Drop the sentence "38,120 articles in the pipeline" unless defined as in §2.
* Still forbidden: leakage-free, accuracy, end-to-end quality, ONNX efficiency, target-conditioned evidence.
