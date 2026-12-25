# Audit tools: leakage, baselines, inference benchmark

Three new, data-agnostic tools. None has been run on real data (no data or checkpoints in the build container). The only outputs so far come from **synthetic test fixtures** (`tests/test_*.py`) and say nothing about NewsIntel.

Tests: `python -m pytest tests/test_audit_leakage.py tests/test_baselines.py tests/test_bench_inference.py -q` (39 pass).

## 1. `ml/evaluation/audit_leakage.py`

```bash
# defaults to <root>/data/distill/task{1,2,3}_*.parquet; --root via NEWSINTEL_ROOT
python -m ml.evaluation.audit_leakage --task relevance  --out reports/leak_relevance.json
python -m ml.evaluation.audit_leakage --task event_type --out reports/leak_event_type.json \
    --cluster-col incident_id --source-col source
python -m ml.evaluation.audit_leakage --task evidence   --target-col target --out reports/leak_evidence.json
python -m ml.evaluation.audit_leakage --task evidence --data ev.parquet --split-manifest splits.json
python -m ml.evaluation.audit_leakage --task relevance --scheme training_lineage   # 80/10/10 seed-13 (ml/training)
```

Input layouts (from `ml/evaluation/eval_bundles.py`):

| task | file | columns | split reproduced |
|---|---|---|---|
| relevance | task1_relevance_dataset.parquet | `text,label` | `train_test_split(0.2, rs=0, stratify=label)` |
| event_type | task2_eventtype_dataset.parquet | `article_id,text,has_accident,has_disaster,has_crime` | `train_test_split(0.2, rs=0)` |
| evidence | task3_evidence_dataset.parquet | `article_id,sentence,label` (+ optional `target`) | `GroupShuffleSplit(0.2, rs=0)` by `article_id` |

Manifest: JSON `{"train":[row_pos..],"test":[..]}` or CSV `row,split` / `<id>,split`.

Output JSON: `schema_version=1`, `task`, `scheme`, `synthetic`, `input{path,rows,columns,sha256}`, `params`, `splits{name:{rows,groups}}`, `checks{name:{status,summary,counts,examples,reason,refs}}`, `overall{leakage_free_claim,failing,structural_risks,not_run,statement}`. Status ∈ PASS / FAIL / NOT_RUN / STRUCTURAL_RISK. Examples hold row positions, article ids and 12-hex hashes only, never text.

Checks: `split_granularity`, `exact_duplicates` (NFKC + casefold + punctuation-strip hash, Bengali block preserved), `near_duplicates` (5-word shingles, exact Jaccard ≥ 0.8, LSH-free prefix-filter blocking, cross-split pairs only; evidence is checked at **article** level by joining sentences), `id_overlap`, `cluster_overlap`, `source_overlap`, `prompt_example_overlap`, `threshold_tuning_on_reported_rows`, `duplicate_text_label_conflicts` (text-only and text+target variants).

Scale: about 10 s for 20k synthetic docs of 250 words on one core (so ~30 s expected at 50k). If any block exceeds `--max-block` and nothing was found, the status is NOT_RUN (incomplete), never PASS. `leakage_free_claim` is true only if every check ran and passed. The two structural checks are RISK by construction for relevance and event_type, so that claim is effectively unreachable until the pipeline changes.

Prompt-overlap result from reading the code: `newsintel_staging/llm/prompts/*.py` has no few-shot article examples (zero-shot schema and instruction text, plus `e.g.` fragments such as `"Dhaka-Comilla highway"`). The check scans every prompt string line of ≥30 normalized characters for containment in eval texts. Short `e.g.` fragments fall below that cutoff, so it cannot rule out overlap on them.

## 2. `ml/evaluation/baselines.py`

```bash
python -m ml.evaluation.baselines rule-detector --data task1.parquet --text-col text --label-col label --out rule_rel.json
python -m ml.evaluation.baselines rule-detector --data task2.parquet --type-cols has_accident,has_disaster,has_crime
python -m ml.evaluation.baselines bm25-evidence --data task3.parquet --query-col target --out bm25.json
python -m ml.evaluation.baselines evidence-classifiers --data task3.parquet --target-col target --target-type-col target_type
python -m ml.evaluation.baselines sweep --data scores.csv --score-col p --label-col y --out sweep.json
```

Python API: `RuleBasedDetector`, `BM25`, `rank_units`, `evaluate_evidence_retrieval`, `fit_evidence_classifiers`, `OracleExample` / `run_oracle_ablation`, `threshold_sweep`, `risk_coverage` / `aurc`, `abstention_band_sweep`, `bootstrap_ci`, `detect_language`, `metrics_by_language`.

* Every metric is a ratio `{num, den, value}`. Bootstrap is a percentile interval with fixed seed (default 0), resampling rows, or articles when `groups` is given.
* Rule baseline: prefilter EN and BN regexes (`newsintel_staging/pipeline/prefilter.py:59,95`); positive iff hit count ≥ 1. The relevance mapping (any of the four types) is an assumption to check against how `task1` labels were built.
* BM25: Okapi, k1=1.5, b=0.75, Lucene idf, IDF over all sentences in the supplied frame; ranks inside each (article, target) unit. A seeded random ranker is included as a floor.
* Evidence classifiers: TF-IDF 1–2-gram + LR. The conditioned variant adds type×word crossed features, target/sentence overlap and a BM25 pair score (IDF from train rows only). Both use the identical split (default `GroupShuffleSplit(0.2, rs=0)` by article id) and a fixed 0.5 threshold. The threshold is never tuned on test. Reports a paired grouped-bootstrap F1 difference.
* The registry declares the evidence model as `text-pair`, but `eval_bundles.py:160-166,173` scores single sentences, so the conditioned variant above is a **new ablation**, not a reproduction of a shipped model.
* Oracle interface:
  * `selector(ex) -> [sentence idx]`
  * `extractor(ex, evidence_sentences, gold_entities|None) -> {"entities": set, "relations": set}`
  * Conditions are `predicted`, `oracle_evidence`, `oracle_entities` and `oracle_evidence_entities`, with `headroom` = oracle F1 minus predicted F1.
* Abstention: `threshold_sweep` (flagged fraction vs P/R/F1), `risk_coverage` + `aurc` (trapezoid over distinct thresholds; hand-checked in tests), `abstention_band_sweep` (|p−t|<w, with abstained true positives reported).

## 3. `ml/evaluation/bench_inference.py`

```bash
python -m ml.evaluation.bench_inference --self-test --out bench_selftest.csv      # SYNTHETIC toy graph
python -m ml.evaluation.bench_inference --models-root models/generic --batch-sizes 1 8 32 \
    --seq-lens 64 128 256 --warmup 5 --reps 30 --threads 0 --include-fp32 --compare-pytorch --out bench.csv
python -m ml.evaluation.bench_inference --onnx path/model_int8.onnx --name relevance
```

CSV columns are `bench_inference.COLUMNS`: `run_id,status,reason,backend,model,model_file,file_size_mb,param_count,batch_size,seq_len,warmup,reps,threads,median_ms,mean_ms,std_ms,p95_ms,p99_ms,min_ms,max_ms,sentences_per_s,tokens_per_s,rss_before_load_mb,rss_after_load_mb,peak_rss_mb,cpu_model,cpu_count,python,numpy,onnxruntime,onnx,torch,transformers,providers,synthetic,timestamp_utc,notes`.

Limits to state in the manuscript:
* Inputs are synthetic token ids, so tokenizer time is excluded and batches are full-length with no padding.
* `peak_rss_mb` is the process-lifetime `ru_maxrss` high-water mark, so run one process per model for clean peaks.
* `param_count` for ONNX needs the `onnx` package, else "unknown".
* Missing models, or torch/transformers absent, give `NOT_RUN` rows with a reason. Nothing is estimated.
* The PyTorch path is **untested here** (no torch in the container). The NOT_RUN branch is tested.
* `--self-test` timings describe a toy embedding→mean→linear graph (`synthetic=True`) and must not be cited as NewsIntel results.

## Structural leakage findings from reading the code

Labels: CONFIRMED_BY_CODE = the code path itself guarantees the property. NEEDS_DATA = the mechanism exists, but magnitude or presence needs the real parquet.

| # | Finding | Evidence (file:line) | Status |
|---|---|---|---|
| 1 | **Thresholds are selected on the same held-out 20% that is later reported.** `calibrate_thresholds` sweeps `_best_threshold` (max F1, ties to higher threshold) on the test rows and writes the bundle threshold files. `eval_bundles` then reports P/R/F1 "at the calibrated threshold" on the identical `train_test_split(..., random_state=0)` rows. The reported F1 is selection-biased upward. This applies to relevance and to each event-type label. | split `ml/inference/calibrate_thresholds.py:111,132`; selection `:119,:141`, `_best_threshold` `:84-103`; reported `ml/evaluation/eval_bundles.py:92,99,115,126` | CONFIRMED_BY_CODE (bias size: NEEDS_DATA) |
| 2 | **Relevance and event-type splits are row-level, not group-level.** `train_test_split` over row indices. Rows from one article (event_type has `article_id`; relevance has **no id column at all**) and syndicated near-copies can sit in both train and test. | `calibrate_thresholds.py:111,132`; `eval_bundles.py:92,115`; same in notebook cells `finetune_xlmr` / `train_binary` (`notebooks/colab/colab_build_classifiers.ipynb` cell 20, 8) | CONFIRMED_BY_CODE (prevalence: NEEDS_DATA) |
| 3 | **Evidence uses `GroupShuffleSplit` on `article_id`, which stops same-article leakage only.** Near-duplicate or syndicated articles carry different ids and can land in different groups. Upstream dedup is exact `body_hash` only. | `eval_bundles.py:156`; `newsintel_staging/pipeline/clean.py:166-168` | CONFIRMED_BY_CODE (mechanism); NEEDS_DATA (how many) |
| 4 | **Evidence-classifier threshold is a fixed 0.5** in `eval_bundles`, so no threshold-selection leak there. Model selection during fine-tuning is unverified. | `eval_bundles.py:169` | CONFIRMED_BY_CODE (threshold); NEEDS_DATA (training log) |
| 5 | **Two different split lineages exist.** `ml/training/train_event_detector.py` and `train_event_classifier.py` use 80/10/10 with seed 13. They tune the threshold on **valid** (recall floor 0.97 for the detector; per-label max-F1 for the classifier) and report on test. That is clean in principle. The shipped bundles were instead calibrated and evaluated with the Colab-notebook 80/20 `random_state=0` split. If a published checkpoint came from the notebook, `ml/training` metrics do not describe it, and vice versa. | `train_event_detector.py:163-164,257-275`; `train_event_classifier.py:179-182,284-306` | CONFIRMED_BY_CODE (both exist); NEEDS_DATA (which produced the checkpoints) |
| 6 | **Evidence lineage 2 cannot be replayed.** `prepare_evidence_dataset.py` shuffles document ids with the global `random` state (80/10/10 by `document_id`), after other `random` calls, and writes `evidence_{train,valid,test}.jsonl`. Reconstruction needs those jsonl files or a manifest. `audit_leakage --scheme training_lineage` raises for evidence on purpose. | `ml/preprocessing/prepare_evidence_dataset.py:101,161-164,528-534`; `ml/training/train_evidence_selector.py:125` | CONFIRMED_BY_CODE; NEEDS_DATA (manifest) |
| 7 | **XLM-R fine-tuning evaluates on the held-out `te` split every epoch** (`eval_strategy='epoch'`, `eval_dataset=dte`, `save_strategy='no'`). No best-epoch selection, so the final epoch is used and bias is limited to anyone choosing epochs by hand. Hyperparameters are not shown to be tuned on it. | notebook `colab_build_classifiers.ipynb` cell 20 (`finetune_xlmr`) | CONFIRMED_BY_CODE (eval-on-test each epoch); NEEDS_DATA (whether epochs or LR were adjusted after looking) |
| 8 | **Relevance labels are silver, and easy negatives are unverified.** Positives = Pass-1 non-`no_event` (LLM). Hard negatives = Pass-1 `no_event`. Easy negatives = up to 20,000 random corpus articles "not yet LLM-labeled", labelled 0 without any teacher check. Reported relevance F1 therefore measures agreement with the teacher plus an unlabeled-as-negative assumption, not human gold. | notebook cell 10 (`N_RANDOM_NEG = 20_000`, `label = ~no_event`) | CONFIRMED_BY_CODE; NEEDS_DATA (actual negative mix) |
| 9 | **Event/incident-cluster leakage is not controlled anywhere.** The cluster key is `(event_type, subtype, geo_id, date)`, but no split uses it, so one incident's several articles can span train and test. The audit needs an `incident_id`-to-article map (stage 11/13 parquet) joined onto the datasets. | `newsintel_staging/pipeline/cluster.py:151,240`; no split references cluster ids | CONFIRMED_BY_CODE (not controlled); NEEDS_DATA (extent) |
| 10 | **Source/outlet leakage is not controlled.** No split stratifies or holds out by source. `bd_eng_news_daily` is multi-outlet, so outlet style cues are shared across splits. A `source` column is needed from the canonical parquet. | splits above; none take a source column | CONFIRMED_BY_CODE (not controlled); NEEDS_DATA (source column) |
| 11 | **Few-shot prompt overlap: none by construction.** Pass-1/Pass-2 prompts are zero-shot (instructions + JSON schema + `e.g.` fragments), so there are no embedded example articles to leak into test. The scan is still run (≥30-char lines). | `newsintel_staging/llm/prompts/pass1.py:15-30`, `accident.py:17-20`, `crime.py:42-51` | CONFIRMED_BY_CODE |
| 12 | **Evidence task-schema mismatch.** The registry declares the evidence model as `text-pair`, but `eval_bundles` scores single sentences ("how this checkpoint was trained"). Reported evidence F1 is for a different input form than serving uses. | `eval_bundles.py:160-166,173` | CONFIRMED_BY_CODE (the note itself says so) |
| 13 | **Same sentence, different labels.** The evidence builder creates positives and negatives per (target_type, target) from the same article sentences, so the same sentence can legitimately appear with different labels under different targets. The audit separates this (text+target key) from true conflicts. | `prepare_evidence_dataset.py:149-155,288-300` | NEEDS_DATA |

Priority for the manuscript: findings 1, 2, 3 and 8 change how the headline numbers may be worded (silver-label agreement on a row-level split with test-selected thresholds). Run the audit and re-score with a threshold chosen on a separate validation slice before quoting any F1 as generalisation.
