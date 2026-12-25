# 17 — Missing-evidence register and prioritised remaining experiments

Priority: **P0** blocks any numeric claim; **P1** blocks a claim reviewers will test; **P2** strengthens. "Source" = where it should exist. Provide P0/P1 Drive items next and I will convert the rows to VERIFIED.

## A. Missing artefacts

| ID | Missing item | Why it matters | Source | Prio |
|---|---|---|---|---|
| M01 | All `reports/generic/*.json/csv` (5 model metrics, per-class, e2e summary, error CSVs) | every metric is currently HISTORICAL UNVERIFIED; 4-d.p. values absent | Drive | P0 |
| M02 | Bundle `config.json`/`id2label`, thresholds, `model_manifest.json`, tokenizer hashes for the five HF revisions | label-mapping reconciliation; which operating point (0.0982 vs 0.81) ships | Drive / HF | P0 |
| M03 | Which training lineage (A/B) produced each published bundle; train/val/test manifests | decides whether the Aug-11 "held-out" rows were unseen; resolves README vs commit metrics | training logs | P0 |
| M04 | Split files: `data/generic/processed/{ner,re,evidence}_*.jsonl`, `data/distill/task{1,2,3}_*.parquet` | counts, class balance, leakage audit | Drive | P0 |
| M05 | `data/llm_calls/llm_calls.jsonl` | teacher mix, failure/retry counts, true call count, per-row teacher | Drive | P1 |
| M06 | Source of 758,000 and 38,120 | numbers in v0.1 with no origin | author memory / old notebooks | P1 |
| M07 | Per-source × language × month corpus tables; Pass-1 language mix | language-composition claims; per-language metrics | `01/02/03` parquets | P1 |
| M08 | Prediction files / probabilities for held-out rows of all five models | recompute P/R/F1/AUC independently, per language/source, CIs | Drive | P1 |
| M09 | `sample_extracted_events.jsonl` (notebook 07) + Pass-2 parquets | e2e old vs new | Drive | P1 |
| M10 | Training logs (`trainer_state.json`, Colab outputs): epochs completed, best checkpoint, runtime, GPU | training config/time rows | Colab / Drive | P1 |
| M11 | ONNX INT8 bundles | latency, throughput, peak memory, INT8-vs-FP32 | HF | P1 |
| M12 | `01_dataset_download_report.csv`; dataset cards/licences (WikiANN, MultiCoNER, Re-DocRED, SemEval, FEVER, HotpotQA, Kaggle sources) | auxiliary-data counts; licence compatibility | Drive / web | P1 |
| M13 | Base-model revision of `xlm-roberta-base`; library versions of the publishing runs | reproducibility | Colab logs | P2 |
| M14 | RE per-class metrics for 7 undocumented relations; NER FACILITY row | complete per-class tables | `re_per_relation_metrics.csv`, `ner_per_label_metrics.csv` | P2 |
| M15 | Prefilter recall cell on a random (not pre-selected) labelled sample | unbiased recall | new run | P1 |
| M16 | Human gold labels | any accuracy claim | PLANNED (Gold-300) | P0 for a PhD-grade paper |
| M17 | Explanation of discrepancies: 0.9107 vs 0.9074 (same threshold 0.81); 0.668 vs 0.6868 (evidence); relevance 3,218 vs 4,038 test rows | internal consistency of the Aug-11 results | author / rerun `eval_bundles.py --dry-run` | P1 |
| M18 | Which teacher produced which Pass-1/Pass-2 row | heterogeneity analysis | M05 | P1 |
| M19 | Data date range per source | scope statement | parquets | P2 |

## B. Prioritised remaining experiments

| # | Experiment | Resources | Est. runtime (ESTIMATE) | Unlocks |
|---|---|---|---|---|
| 1 | Recompute all five models' metrics from saved predictions, per language/source, with bootstrap CIs | CPU, M01/M04/M08 | < 1 h | verified results table |
| 2 | Leakage audit on real splits (3 classifier tasks + NER/RE) | CPU, M04 | < 30 min | `11` data phase |
| 3 | Re-split by near-duplicate/incident cluster; choose thresholds on a validation slice; re-score INT8 bundles | CPU (+ GPU if retraining) | 1–2 h rescoring; retrain 15–60 min/model on L4 | leakage-controlled silver metrics |
| 4 | `e2e_v2` old vs new + ablation | CPU, M09 | minutes | artefact vs real error |
| 5 | CPU benchmark of five INT8 bundles (+FP32/PyTorch) | CPU box, ≥ 8 GB | ≈ 30 min | compute table |
| 6 | **Gold-300 annotation** (+ κ/α) and scoring of the frozen system | 2 annotators + adjudicator | ≈ 60–100 person-hours over 2–4 weeks | defensible accuracy |
| 7 | Baseline/ablation table (BM25, unconditioned vs conditioned evidence, oracle headroom, abstention) | CPU | ≈ 1 h | `14` |
| 8 | Teacher-mix stratified agreement; Pass-1 saturation analysis | CPU, M05 | minutes | silver-quality section |
| 9 | Multi-seed (3–5) retraining of the 5 students for CIs | GPU (L4/A100) | ≈ 3–6 GPU-hours total (very rough) | variance estimates |
| 10 | Prefilter recall on a random labelled sample from the full corpus (Gold-300 stage includes it) | annotators | within 6 | unbiased recall |
| 11 | Crop-report extension track (≥ 300 items needed; currently 57–61) | data + annotation | weeks | separate paper section |

## C. Status after the Drive `reports/generic` intake
| ID | Item | New status |
|---|---|---|
| M01 | `reports/generic` metrics | **Received** (19 files): metrics, per-class tables, e2e summary, errors, confusion PNGs, evidence/NER predictions, funnel, benchmark, download report. Missing from the folder: `relevance`/`event_type` prediction files, `re` predictions, `ner_test_predictions` beyond a 1,000-row sample, relation/field gold-pred pairs. |
| M06 | origin of 38,120 | **Resolved** (student pipeline Stage-4 output). ≈758,000 still unexplained. |
| M10 | training logs/config | **Partly resolved**: effective epochs/batch/lr/seed/max-len for all five from the metrics `config` blocks. Runtime, GPU, epochs completed, best checkpoint, library versions still MISSING. |
| M12 | auxiliary downloads | **Partly resolved**: downloaded row counts (WikiANN, MultiCoNER, Re-DocRED, SemEval). Licences and *used* counts still MISSING. |
| M14 | per-class tables | **Resolved** for NER (10 types) and RE (14 relations with support; 5 have none). |
| M17 | internal conflicts (0.9107 vs 0.9074; relevance 3,218 vs 4,038) | **Explained**: the Aug-11 rescoring used another dataset (4,038 rows incl. random negatives) than the published relevance test (1,124 Pass-1 rows). The 0.9107-vs-0.9074 and 0.668-vs-0.6868 discrepancies remain unexplained (both inside the Aug-11 pipeline). |
| M02 | bundle configs/thresholds | still MISSING (thresholds known from metric files: relevance 0.098166; event-type 0.675/0.75/0.55) |
| M03, M04, M05, M07, M08(partial), M09, M11, M13, M15, M16, M18, M19 | | still MISSING |

## D. Next Drive folders/files that would help most (in order)
1. `models/generic/*` — **only** `config.json`, `*threshold*.json`, `model_manifest.json`, tokenizer files and the ONNX bundles (weights optional): label maps, shipped thresholds, parameter counts, INT8 sizes; ONNX needed for the benchmark.
2. `data/generic/processed/` (ner/re/evidence train/valid/test jsonl) and `data/distill/` (task1–3 parquets): split sizes/class balance, the cross-split leakage audit, full NER test composition.
3. `data/llm_calls/llm_calls.jsonl`: teacher mix, failures/retries, per-call latency, true call count.
4. `data/staging/` reports and parquets (at least `02_dedup_report.json`, `04_pass1_filter_report.json`, `12_evaluation_metrics.json`, `*_report.json`, and `03_pass1_results.parquet` + canonical `source`, `language`, `published_at`): source/language/date tables; Pass-1 language mix; the ≈758k question.
5. `artifacts/generic/sample_extracted_events.jsonl` and the Pass-2 parquets: run `e2e_v2` on the full pairs.
6. Colab/Trainer logs (`trainer_state.json`, `train_runtime`) for the five trainings.
Sharing: "Anyone with the link" works; no weights are needed for items 2–6. Only host `drive.google.com` and `drive.usercontent.google.com` have been allowed for this session.

## E. Status after the root-folder intake (supersedes §A/§C/§D where they conflict)
Resolved: M02 (thresholds, manifests, label maps via `model_manifest.json` + threshold files; weights not needed), M03 (lineage A confirmed), M04 (splits), M05 (call log), M07 (corpus tables), M08 (relevance/event-type via cached scores; NER/evidence predictions only as before), M09 (`sample_extracted_events.jsonl` + Pass-2 → real `e2e_v2`), M11 (INT8 bundles benchmarked), M17 (Aug-11 vs published datasets explained), M18 (teacher per Pass-1 row: 65% logged), M19 (date ranges), M10 partly (steps/epochs from checkpoint counts; runtimes/GPU still unknown).
Still missing: (1) ≈758,000 origin (hypothesis: 758 → 758,000 slip); (2) training runtimes, GPU, library versions, base-model revision; (3) FP32 `model.onnx`/PyTorch numbers and INT8-vs-FP32 accuracy for NER/RE/evidence (weights/FP32 not downloaded; relevance/event-type INT8 checked); (4) RE/NER full-test prediction files (only 1,000 NER sentences; none for RE); (5) event-type near-duplicate audit; (6) provenance of the 3,954 unlogged Pass-1 labels (older runs; `llm_calls_backup_20260704_123353.jsonl` and `xlmr_run.jsonl` on Drive not analysed); (7) licences of Kaggle sources and auxiliary datasets; (8) Gold-300; (9) HF-side confirmation of the published revisions (NER conflict); (10) manual validation of the relaxed e2e evaluator.
Next best Drive items: `data/llm_calls/llm_calls_backup_20260704_123353.jsonl`, `xlmr_run.jsonl`, `models/*/model.onnx` (FP32) for one or two models, Colab/Trainer logs.
