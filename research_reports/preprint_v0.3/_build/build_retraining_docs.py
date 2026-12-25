"""05_RETRAINING_CONFIGS.json and 06_RETRAINING_RESULTS.csv (statuses: PENDING / SMOKE_ONLY / EXECUTED_PROXY)."""
import csv, json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]
P = "PENDING"
orig = {"model_name": "xlm-roberta-base", "epochs": 2, "batch_size": 16, "lr": 2e-5, "max_length": 256, "seed": 13, "precision": "fp16 when CUDA", "optimizer": "AdamW (HF default)", "lr_scheduler": "linear (HF default)", "weight_decay": 0.0}
cfg = {
 "_meta": {"purpose": "Frozen retraining plan for preprint v0.3. Nothing here has been executed on GPU; status PENDING unless stated.",
           "base_commit": "a34edb49dbd99d6f91d325ebfeccdb3842ba87f3", "new_code": ["ml/training/retrain_v3.py", "ml/training/_span_metrics.py", "ml/evaluation/analyze_retrain_v3.py", "ml/data_splits/ (split + materialize)"],
           "protocol": {"freeze": "frozen_config.json (+ sha256) written before training; inputs hashed", "selection": "best checkpoint by VALIDATION metric only (NER entity-F1, RE macro-F1) - identical to the original scripts",
                        "test": "evaluated exactly once after training; TEST_LOCK prevents a second evaluation", "outputs": "NEW directory only; non-empty output dir => refuse; existing checkpoints/reports never touched",
                        "predictions": "labels + row index only (no text)", "environment": "run_environment.json records GPU, runtime, host/GPU peak memory, library versions, best checkpoint, epochs completed"},
           "colab_notebook": "notebooks/retrain_v3_ner_re_colab.ipynb (not executed)",
           "hardware_estimate_ESTIMATE": "NVIDIA L4/A100 (Colab): NER ~15-40 min, RE ~20-45 min for 2 epochs (batch 16; 38.5k NER sentences / 99k RE pairs). Real values must be taken from run_environment.json.",
           "smoke_test": {"status": "SMOKE_ONLY", "what": "retrain_v3.py ran end to end on CPU with a randomly initialised 2-layer miniature XLM-R on 200 NER rows / 300 RE rows and on synthetic fixtures (tests/test_proxy_and_retrain_v3.py). Proves the code path and guards; produces NO result.", "environment": "4 vCPU Xeon 2.30 GHz, torch 2.16 CPU, transformers 5.27, datasets 5.2"}},
 "models": {
  "ner": {"status": P, "reason": "original split: 17.44% of test sentences duplicate training; WikiANN partitions pooled", "architecture": "XLMRobertaForTokenClassification, 23 BIO tags", "hyperparameters": orig,
          "original_run": {"epochs": 2, "batch_size": 16, "lr": 2e-5, "seed": 13, "test_entity_f1": 0.840719, "split": "original (row-level shuffle)", "source": "Drive ner_test_metrics.json"},
          "v3_data": {"splits": "research_reports/preprint_v0.3/manifests/ner_split_manifest.json", "train/valid/test": "38,530 / 10,965 / 10,918", "note": "valid/test are ~97.5% English; Bengali news NER has 16 test sentences"},
          "command": "python -m ml.training.retrain_v3 --task ner --splits <flat v3 dir> --out <new dir> --epochs 2 --batch-size 16 --lr 2e-5 --max-length 256 --seed 13"},
  "re": {"status": P, "reason": "original split: 97.12% of test pairs share a training sentence", "architecture": "XLMRobertaForSequenceClassification, 19 classes, [E1]/[E2] marker tokens", "hyperparameters": orig,
         "original_run": {"epochs": 2, "batch_size": 16, "lr": 2e-5, "seed": 13, "test_macro_f1": 0.78196, "test_accuracy": 0.939303, "split": "original (row-level shuffle of pairs)", "source": "Drive re_test_metrics.json"},
         "v3_data": {"splits": "research_reports/preprint_v0.3/manifests/re_split_manifest.json", "train/valid/test": "98,978 / 12,374 / 12,371", "note": "HAS_PRODUCTION_AMOUNT support 3/0/0; HAS_CROP and HAS_AFFECTED_COUNT 1 test example each; 5 of 19 relations still lack test support"},
         "command": "python -m ml.training.retrain_v3 --task re --splits <flat v3 dir> --out <new dir> --epochs 2 --batch-size 16 --lr 2e-5 --max-length 256 --seed 13"},
  "relevance": {"status": "NOT_RETRAINED (decision: PLANNED optional)", "audit": "exact duplicates 0; test rows with a near-duplicate in train 6 (0.53%); 60 incident keys span partitions (25 original test articles belong to an incident key that spans partitions); 2 cross-prefix suffix groups spanned partitions",
                "decision_rule": "retrain if >1% of test rows are affected or the revised split cannot be evaluated independently with the existing checkpoint",
                "decision": "Existing checkpoint evaluated on the ORIGINAL test with leaked rows removed (bounds: removing the 6-7 near-duplicate rows changes F1 by at most 0.004; removing 25 incident-overlap rows by at most 0.015). Retraining on the v3 grouped split is recommended for the final paper (incident grouping) but not required to bound the effect.",
                "retrain_cost_ESTIMATE": "3 epochs, batch 16, 8,993 rows: ~10-20 min on L4; script: existing ml/training/train_event_detector.py with a v3 label parquet (needs a small wrapper, not written)", "hyperparameters_published": {"epochs": 3, "batch_size": 16, "lr": 2e-5, "fp16": True, "max_length": 256, "seed": 13, "recall_floor": 0.97}},
  "event_type": {"status": "NOT_RETRAINED (decision: PLANNED optional)", "audit": "test rows with a near-duplicate in train 2 (0.18%); same incident overlap as relevance", "decision": "same rule as relevance; effect bounded; retraining optional", "hyperparameters_published": {"epochs": 3, "batch_size": 16, "lr": 2e-5, "max_length": 256, "pos_weight_cap": 10.0, "seed": 13}},
  "evidence": {"status": "NOT_RETRAINED (decision: PLANNED optional)", "audit": "document overlap 0; 14.09% of test sentences also in train, concentrated in FEVER (1,800 of 1,840 FEVER test rows)",
               "decision": "Existing predictions re-scored on the original test with leaked rows removed (RECOMPUTED): pooled F1 0.6865 -> 0.6601; news-domain F1 0.5961 -> 0.5974 (7,479 rows). A v3 evidence model would be evaluated on news-domain rows only because FEVER virtually disappears from valid/test.",
               "hyperparameters_published": {"epochs": 5, "early_stopping_patience": 2, "batch_size": 256, "lr": 5e-5, "warmup_ratio": 0.06, "max_length": 192, "precision": "bf16", "seed": 13}},
 }}
(OUT / "05_RETRAINING_CONFIGS.json").write_text(json.dumps(cfg, indent=2) + "\n")
H = ["model", "split_version", "model_family", "status", "metric", "value", "ci95", "test_n", "source", "note"]
rows = [
 ["ner", "v3", "XLM-R base (published architecture)", "PENDING", "entity-F1", "", "", "10918", "-", "GPU required; notebook prepared; no result exists"],
 ["re", "v3", "XLM-R base (published architecture)", "PENDING", "macro-F1 (supported classes)", "", "", "12371", "-", "GPU required; notebook prepared; no result exists"],
 ["relevance", "v3", "XLM-R base", "NOT_RETRAINED", "-", "", "", "1124", "05_RETRAINING_CONFIGS.json", "effect bounded on the original test; retraining optional/PLANNED"],
 ["event_type", "v3", "XLM-R base", "NOT_RETRAINED", "-", "", "", "1119", "05_RETRAINING_CONFIGS.json", "effect bounded; retraining optional/PLANNED"],
 ["evidence", "v3", "XLM-R base", "NOT_RETRAINED", "-", "", "", "11524", "05_RETRAINING_CONFIGS.json", "re-scored on filtered original test instead (07_COMPONENT_METRICS_BEFORE_AFTER.csv)"],
 ["ner/re code path", "synthetic + 200/300-row subsets", "tiny random XLM-R", "SMOKE_ONLY", "-", "", "", "", "tests/test_proxy_and_retrain_v3.py", "proves retrain_v3.py runs, writes frozen config/TEST_LOCK, refuses overwrite; numbers meaningless and not reported"],
]
with open(OUT / "06_RETRAINING_RESULTS.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(H); w.writerows(rows)
print("ok")
