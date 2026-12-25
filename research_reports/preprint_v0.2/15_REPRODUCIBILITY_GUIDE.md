# 15 — Reproducibility guide and Drive-intake protocol

You said you will supply real Google-Drive outputs later. This guide is arranged so that each supplied artefact turns one or more **MISSING / HISTORICAL UNVERIFIED** items into VERIFIED with one command. Nothing below has been executed on real data.

## 0. Environment (what exists today)
```bash
git clone https://github.com/saidylive/Newsintel-AI-Master && cd Newsintel-AI-Master
git checkout a34edb49dbd99d6f91d325ebfeccdb3842ba87f3     # audited commit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,train]" && pip install -e "apps/backend[dev]" matplotlib scikit-learn scipy pyarrow
make test            # full suite (this audit's container: 461 passed / 8 failed, all 8 = missing optional deps)
make registry        # registry <-> code check
```
No lock file exists for the ML stack: record `pip freeze > research_reports/preprint_v0.2/env_freeze.txt` on the machine that produces any reported number. Colab runs: record `python --version`, `torch.__version__`, `transformers.__version__`, GPU name.

## 1. Drive artefacts to provide (ordered by value) and what each unlocks

| Priority | Artefact (path on Drive `MyDrive/newsintel-ai/`) | Unlocks |
|---:|---|---|
| 1 | `reports/generic/*.json` and `*.csv` (relevance_metrics, event_type_metrics, evidence_metrics, ner_test_metrics, ner_per_label_metrics, re_test_metrics, re_per_relation_metrics, e2e_eval_summary) | verify every historical metric at 4 d.p.; per-class tables for all 19 relations |
| 2 | `models/generic/*/` **config.json, tokenizer files hash, `model_manifest.json`, `*_threshold*.json`** (weights optional) | label-mapping reconciliation; which threshold ships (0.0982 vs 0.81); which lineage trained which bundle |
| 3 | `data/generic/processed/{ner,re,evidence}_{train,valid,test}.jsonl` + `data/distill/task{1,2,3}_*.parquet` | split sizes/class balance; leakage audit; recompute metrics from predictions |
| 4 | `data/llm_calls/llm_calls.jsonl` | teacher-model mix, retries/failures, latencies, true call count (26,857 vs 13,150) |
| 5 | `data/staging/{01..13}_*.parquet` + `*_report.json` | per-source/language/month tables; 758k/38,120 reconciliation; Pass-1 language mix |
| 6 | `artifacts/generic/sample_extracted_events.jsonl`, `reports/generic/*_errors.csv` | e2e old-vs-new; error analysis |
| 7 | HF bundles `model_int8.onnx` (5 files) | latency/throughput/memory; INT8 vs FP32 |
| 8 | training logs / `trainer_state.json` / Colab notebook outputs with `train_runtime` | epochs completed, training time, best checkpoint, hardware |
| 9 | `01_dataset_download_report.csv`, Kaggle dataset licence pages | auxiliary-dataset rows and licences |

Place them under `research_reports/preprint_v0.2/drive_intake/<same relative path>` (git-ignored by the privacy rule below) or give me a path; then I regenerate the tables.

## 2. Commands that regenerate each evidence item

```bash
export NEWSINTEL_ROOT=/path/to/MyDrive/newsintel-ai          # holds models/ data/ reports/ artifacts/

# (a) leakage audit — replaces 11_LEAKAGE_AUDIT.json static phase with data results
python -m ml.evaluation.audit_leakage --task relevance  --out research_reports/preprint_v0.2/leak_relevance.json
python -m ml.evaluation.audit_leakage --task event_type --cluster-col incident_id --source-col source --out research_reports/preprint_v0.2/leak_event_type.json
python -m ml.evaluation.audit_leakage --task evidence   --out research_reports/preprint_v0.2/leak_evidence.json

# (b) metrics from the INT8 bundles (HEAD pipeline); then recompute independently from saved probabilities
python ml/evaluation/eval_bundles.py --dry-run
make evaluate MODEL=named_entity_recognition                 # and the other four

# (c) end-to-end, old vs new, with ablation
python -m ml.evaluation.e2e_v2 --predictions $NEWSINTEL_ROOT/artifacts/generic/sample_extracted_events.jsonl \
   --silver $NEWSINTEL_ROOT/data/staging --out research_reports/preprint_v0.2/e2e_v2_real --bootstrap 1000 --seed 13

# (d) baselines / abstention
python -m ml.evaluation.baselines bm25-evidence --data $NEWSINTEL_ROOT/data/distill/task3_evidence_dataset.parquet --out research_reports/preprint_v0.2/bm25.json

# (e) CPU benchmark (one process per model for clean peak RSS)
python -m ml.evaluation.bench_inference --models-root $NEWSINTEL_ROOT/models/generic --batch-sizes 1 8 32 --seq-lens 64 128 256 \
   --warmup 5 --reps 30 --include-fp32 --compare-pytorch --out research_reports/preprint_v0.2/12_bench_real.csv

# (f) Gold-300 (see 13_GOLD_300_READINESS.md)
python -m ml.evaluation.gold300 sample --accepted acc.parquet --rejected rej.parquet --out g300/ --seed 20260101
```

## 3. Minimal manifest of hashes to record (use this script; no repo dependency)
```bash
cd $NEWSINTEL_ROOT && find models data/distill data/generic/processed reports artifacts -type f \
  \( -name '*.json' -o -name '*.parquet' -o -name '*.jsonl' -o -name '*.onnx' -o -name '*.csv' \) -print0 \
  | sort -z | xargs -0 sha256sum > research_reports/preprint_v0.2/drive_sha256.txt
```
`18_ARTIFACT_MANIFEST.json` lists what exists in *this* package with sha256.

## 4. Privacy and licensing rules applied to this package
* No article text, API keys, credentials, `.env`, or LLM call logs are included. Example IDs only.
* Do not upload `data/staging`, `data/llm_calls`, `data/kaggle` anywhere public: third-party news text and paid-API responses. Release IDs/hashes + code.
* The package has not been published and no production deployment was touched (no edit under `apps/backend/`).

## 5. Known reproducibility obstacles (carry into the paper's "Reproducibility" paragraph)
1. No ML dependency lock file; base checkpoint revision unpinned.
2. Training scripts are percent-format notebooks that run on Colab; config can be overridden by `NEWSINTEL_<MODEL>_<KEY>` env vars (`ml/common/config.py`), so the *effective* config of a published run is only recoverable from its log (MISSING).
3. Splits are not written to disk as manifests; evidence lineage-A uses the global `random` state (`prepare_evidence_dataset.py:528-534`).
4. Teacher outputs depend on provider, model version and sampling; `llm_calls.jsonl` caches responses by (model, prompt) — keep it as an artefact (it is the real "label dataset").
5. The notebook `colab_build_classifiers` source and its stored output disagree on `N_RANDOM_NEG` (20,000 vs 6,000).

## 6. Update
The Drive `reports/generic` folder has been ingested (`20_DRIVE_INTAKE_RECONCILIATION.md`); the remaining Drive artefacts and the Colab cells that produce them are in `17` §D and `21_COLAB_RUNBOOK.md`. Recompute script for the supplied files: `_build/analyze_drive_intake.py` (run with `python -I <intake_dir> <out_dir>`); post-processing of the tables: `_build/apply_drive_intake.py` (JSON files 06 and 11 carry additional inline patches described in 20 §2).
