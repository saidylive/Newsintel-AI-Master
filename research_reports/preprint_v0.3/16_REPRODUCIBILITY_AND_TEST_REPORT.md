# 16 — Reproducibility and test report (v0.3)

## Environment of every run in this package
Container: 4 vCPU Intel Xeon 2.30 GHz, 15 GiB RAM, **no GPU**; Python 3.13.18; numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0, scipy 1.18.1, pyarrow 27.0.0, torch 2.16.0+cu132 (CPU use only; installed late for the smoke test), transformers 5.27.1, datasets 5.2.0, onnxruntime 1.29.0, pytest 9.1.1. Report generated 2026-12-25T16:08:15Z by `research_reports/preprint_v0.3/_build/run_test_report.py` (raw: `test_report_raw.json`).

## Automated tests
| Group | Result | Skipped / failed (with reasons) |
|---|---|---|
| Existing suites (`tests`, `newsintel_staging/tests`, `newsintel_serving/tests`) | **385 passed, 8 failed** | 8 failures are environment-only: 6 × `test_prefilter.py` (`sentence_transformers` not installed) and 2 × `test_serving.py` API tests (`fastapi` not installed). Same 8 as in v0.2. Backend suite (`apps/backend`) not run here. |
| v0.2 tools (Gold-300 v0.1, e2e_v2, audit_leakage, baselines, bench_inference) | **75 passed, 1 skipped** | 1 skip: `tests/test_bench_inference.py:56` — the NOT_RUN-path test is not applicable when torch is installed (it was 76 passed / 0 skipped without torch) |
| v0.3 new (data splits 28, e2e protocols 32, evaluator validation 8, Gold-300 pilot 11, proxy/retrain/analysis 7) | **86 passed, 0 failed** | none |

**All new tests use SYNTHETIC fixtures** (Bengali and English toy sentences, hand-computed metrics). They prove code behaviour — duplicate grouping, deterministic split generation, cross-split leakage detection, configurable thresholds, conflicting labels, group/document/partition integrity, event alignment, incorrect relaxed matches (9 vs 10 counts, ambiguous locations), numeric normalisation (Bangla digits, lakh/crore, units), location ambiguity, missing values (null vs 0), unsupported relations, metric denominators, retraining guards — and **are not empirical validation** of any result. The real-data evidence is the set of RECOMPUTED analyses listed below.

## Synthetic vs real-data validation
| Component | Synthetic tests | Real-data execution |
|---|---|---|
| `ml/data_splits` (build, materialize, manifests) | 28 passed | executed on all five datasets; every materialised file re-hashed identically from the original files |
| `ml/evaluation/audit_leakage_v3` | covered by the 28 + earlier 15 | executed on original and v3 splits of all five datasets |
| `ml/evaluation/e2e_protocols`, `audit_e2e_v2`, `evaluator_ablation`, `build_review_package` | 32 passed | executed on the 7,012-article prediction file vs 9,617 silver events (1,000 bootstrap draws) |
| `ml/evaluation/validate_evaluator` | 8 passed (synthetic judgments only) | **not executed on real judgments: none exist (AWAITING_HUMAN_VALIDATION)** |
| `ml/training/retrain_v3`, `analyze_retrain_v3`, `_span_metrics` | 7 passed (tiny random model) | **XLM-R retraining not executed (PENDING, needs GPU)** |
| `ml/evaluation/proxy_leakage`, `baselines_v3` | covered by smoke/synthetic tests | executed on original and v3 splits (CPU) |
| Gold-300 pilot tooling | 38 passed (27 earlier + 11 new) | pools built and 45 + 225 articles selected from the real corpus; **no annotations exist** |

## How to reproduce (private data root `R`: Drive `newsintel-ai` copy)
```bash
git checkout a34edb49dbd99d6f91d325ebfeccdb3842ba87f3     # then copy the package's code/ folder over the checkout (new files)
M=research_reports/preprint_v0.3/manifests ; P=<private output dir>
python -m ml.data_splits build        --source-root $R --manifest-dir $M --private-dir $P/splits_v3       # ~6 min
python -m ml.data_splits materialize  --source-root $R --manifest-dir $M --private-dir $P/rebuild --datasets all   # verifies sha256
python -m ml.evaluation.audit_leakage_v3 --source-root $R --private-dir $P/splits_v3 --manifest-dir $M --out 04_POST_REMEDIATION_LEAKAGE_AUDIT.json --stats-csv 02_SPLIT_STATISTICS_BEFORE_AFTER.csv
python -m ml.evaluation.proxy_leakage --task ner --splits <flat dir> --label v3 --out ner_v3.json              # CPU proxy
python -m ml.evaluation.baselines_v3  --private $P --intake $R --out baselines_v3_results.json
python research_reports/preprint_v0.3/_build/analyze_filtered_original_eval.py $R <reports/generic dir> filtered_original_eval.json
python -m ml.evaluation.e2e_protocols --help        # four protocols + ablation (see _agent_notes/evaluator.md)
python -m ml.evaluation.validate_evaluator --help   # run after human judgments exist
python research_reports/preprint_v0.3/_build/run_test_report.py test_report_raw.json
```
Seeds: splits 13; bootstraps 13 (1,000 resamples; 500/300 in the evidence baselines); Gold-300 sampling 20260101. Library versions above. Colab (GPU) steps: `notebooks/retrain_v3_ner_re_colab.ipynb`.

## Known reproducibility limits
No lock file for the ML stack (versions recorded here instead); the NER/RE original run configurations come from the metrics files on Drive, the base `xlm-roberta-base` revision remains unpinned; the private data and `llm_calls.jsonl` are not redistributable; bootstrap CIs are percentile intervals over groups (articles or normalised sentences), not model-retraining variance.
