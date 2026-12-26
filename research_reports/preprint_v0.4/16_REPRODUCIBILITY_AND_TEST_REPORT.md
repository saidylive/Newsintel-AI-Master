# Reproducibility and test report (v0.4)

## Environment (this container; CPU only, no GPU)
Python 3.13.18, Linux 6.18 (x86_64, 4 vCPU Intel Xeon @ 2.30 GHz, 16 GB), numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0, pyarrow 27.0.0, scipy 1.18.1, torch 2.16.0 (CPU), transformers 5.27.1, onnxruntime 1.29.0, tokenizers 0.22.2. Code head when this report was produced: `005c664` plus uncommitted v0.4 files on branch `preprint-validation-leakage-remediation`.
GPU training environment (Colab, from the notebook output): NVIDIA L4 (23,034 MiB), torch 2.14.1+cu130, transformers 5.24.1; exact per-run values are in `run_environment.json` (PENDING verification).

## Automated tests
Command: `python -m pytest tests/test_joint_split.py tests/test_data_splits_*.py tests/test_bn_ner_gold.py tests/test_merge_reviewer_files.py tests/test_retrain_v3_articles.py tests/test_proxy_and_retrain_v3.py tests/test_fp32_vs_int8.py tests/test_e2e_v2.py tests/test_e2e_protocols.py tests/test_validate_evaluator.py tests/test_audit_leakage.py tests/test_baselines.py tests/test_bench_inference.py tests/test_gold300_*.py -q`
Result: **203 passed, 0 failed, 1 skipped** (17 s). Skip: `tests/test_bench_inference.py:56`, "torch present: NOT_RUN path not applicable".
**All of these tests use synthetic data or toy models.** Passing them verifies logic (guards, determinism, metric arithmetic, refusal paths), not empirical validity. Existing project suites (v0.3 report): 385 passed, 8 failed for environment reasons (`sentence-transformers`, `fastapi` not installed); the backend suite was not run.

## Real-data validations performed in v0.4 (not unit tests)
| Check | Result | Artifact |
|---|---|---|
| Joint split rebuilt from original files; sha256 of all 27 materialised files vs manifests | identical | `manifests/*`, `JOINT_SPLIT_INTEGRITY.md` |
| Independent cross-task contamination count (from written files) | 2,366 (v3) -> 0 | `joint_split_audit.json` |
| v3 article/evidence splits rebuilt | hashes identical | notebook cell, local run |
| NER/RE v3 splits rebuilt on Colab; post-materialisation audit | hashes identical; 0 FAIL checks on v3, FAIL on original | Colab output (user-provided) |
| FP32 reproduction of published metrics | relevance 0.9166, event 0.8841 exact | `fp32_vs_int8/` |
| Latency (idle shared VM, reruns for outliers) | INT8 ~19 ms vs FP32 ~54 ms, batch 1 | `fp32_vs_int8/latency_cpu_4threads.csv` |

## How to reproduce
1. Data: private Drive copy of `newsintel-ai/` (not redistributed).
2. Splits: `python -m ml.data_splits materialize --source-root <ROOT> --manifest-dir research_reports/preprint_v0.3/manifests --private-dir <OUT> --datasets ner re articles evidence` (hash-verified) and `python -m ml.data_splits.joint_cli materialize --source-root <ROOT> --manifest-dir research_reports/preprint_v0.4/manifests --private-dir <OUT> --what all`.
3. Audit: `python -m ml.evaluation.audit_leakage_v3 ...` and `python -m ml.data_splits.joint_cli audit ...`.
4. Retraining (GPU): `GPU_EXECUTION_SEQUENCE_v0.4.md` (notebooks `retrain_v3_ner_re_colab.ipynb`, `retrain_v4_joint_colab.ipynb`).
5. FP32 vs INT8: `python -m ml.evaluation.fp32_vs_int8 --task <t> --backend fp32|int8 --root <ROOT> --out <dir> [--subsample N]`; latency: `python -m ml.evaluation.bench_inference --models-root <ROOT>/models/generic --models <m> --batch-sizes 1 8 --seq-lens 128 --warmup 5 --reps 30 --threads 4 --compare-pytorch --out <csv>`.
6. Baselines on holdouts: `python -m ml.data_splits.joint_cli baselines ...`; H2 sensitivity: `python -m ml.evaluation.h2_known_source_sensitivity ...`.
7. Package: `python research_reports/preprint_v0.4/_build/build_package.py`.

## Not independently re-executed
Raw corpus ingestion and teacher labelling (hours of paid LLM calls; never re-run); backend stack; model weights were read-only inputs and are not in the package.
