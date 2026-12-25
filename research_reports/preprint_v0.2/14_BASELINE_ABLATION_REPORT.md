# 14 — Baseline and ablation readiness

Legend: **EXISTING-RESULT** (a recorded number from a committed artefact), **IMPLEMENTED-NOT-RUN** (new script, tested on synthetic fixtures only; needs Drive data), **PLANNED** (not implemented). No new real-data result is reported here. Scripts: `ml/evaluation/baselines.py`, `audit_leakage.py`, `bench_inference.py`; notes `_agent_notes/audit_tools.md`; tests `tests/test_baselines.py` (BM25 and AURC checked against hand-computed values).

| # | Requested baseline / ablation | State | Where / command | Needs | Est. cost (CPU unless noted) |
|---|---|---|---|---|---|
| 1 | **Rule-based baseline** (keyword regex EN+BN from `prefilter.py`) for detection/event type | IMPLEMENTED-NOT-RUN. Prefilter keyword/embedding recall vs teacher = **89.4%**, specificity 63.9% (EXISTING-RESULT, 02b output; a related but not identical system: UNION of keyword+embedding+heuristic) | `python -m ml.evaluation.baselines rule-detector --data task1.parquet …` | task1/2 parquets | minutes |
| 2 | **Frozen-embedding + logistic-regression baseline** (MiniLM-L12 multilingual) | EXISTING-RESULT (lineage B, single seed): relevance macro-F1 **0.799**, event-type micro-F1 **0.862**, evidence macro-F1 **0.729**; vs XLM-R fine-tune 0.909 / 0.962 / 0.793 | `colab_build_classifiers.ipynb` output | — | done |
| 3 | TF-IDF sklearn baseline (June 2026) | EXISTING-RESULT, HISTORICAL UNVERIFIED: relevance macro-F1 0.888, ROC-AUC 0.961 on 1,529 samples; different split/sample | `ml/legacy_sklearn/`, `evaluation-status.md` §7 | — | — |
| 4 | **Lexical (BM25) evidence retrieval** | IMPLEMENTED-NOT-RUN (Okapi k1=1.5 b=0.75; seeded random-ranker floor included) | `baselines bm25-evidence --data task3.parquet` | task3 (+ `target` column) | minutes |
| 5 | **Unconditioned evidence classifier** (TF-IDF 1–2-gram + LR on sentence only) | IMPLEMENTED-NOT-RUN | `baselines evidence-classifiers …` | task3 | minutes |
| 6 | **Target-conditioned evidence classifier** (adds type×word crossed features, target/sentence overlap, BM25 pair score) | IMPLEMENTED-NOT-RUN. **A new ablation, not a reproduction of the shipped model**, which was trained/scored on single sentences (commit a34edb4) | same command | task3 with target columns | minutes |
| 7 | XLM-R **pair-input vs single-sentence** on the shipped checkpoint | EXISTING-RESULT only as a sentence in a commit message (F1 0.654 pair vs 0.668 text); the headline 0.6868 differs from 0.668 and is unreconciled | `ml/evaluation/eval_bundles.py` (extend) | bundle + task3 | minutes–1 h |
| 8 | **Oracle evidence selection** | IMPLEMENTED-NOT-RUN (interface `selector(ex)`, `extractor(ex, evidence, gold_entities)`; conditions `predicted / oracle_evidence / oracle_entities / oracle_evidence_entities`; reports headroom) | `baselines.run_oracle_ablation` | gold or silver evidence+entities, extractor callable | minutes |
| 9 | **Oracle entity / relation extraction** | IMPLEMENTED-NOT-RUN (same harness) | same | same | minutes |
| 10 | **Confidence-threshold and abstention variants** | IMPLEMENTED-NOT-RUN: `threshold_sweep`, `risk_coverage`/`aurc`, `abstention_band_sweep` (|p − τ| < w) | `baselines sweep --data scores.csv …` | probability columns | seconds |
| 11 | Teacher-vs-student agreement by teacher model | PLANNED | needs `llm_calls.jsonl` | seconds |
| 12 | INT8 vs FP32 accuracy and latency | IMPLEMENTED-NOT-RUN (`bench_inference.py --include-fp32 --compare-pytorch`; torch path never executed here) | `bench_inference` | bundles (+ torch) | ~30 min |
| 13 | Single-stage vs cascade (error propagation) | PLANNED, enabled by #8–9 and `e2e_v2` | — | predictions | minutes |
| 14 | Multiple seeds / CIs for the five fine-tunes | PLANNED. All existing numbers are single-seed (13) point estimates | retrain | GPU | relevance/event-type ≈ 15–25 min per seed on L4 (ESTIMATE from batch/steps; not measured); evidence ≈ 40–60 min; NER/RE ≈ 15–30 min (ESTIMATE) |
| 15 | Zero-shot LLM baseline on Gold-300 (fair teacher comparison) | PLANNED | costs paid-API tokens — **needs explicit approval and a cost estimate first** (project rule); local Ollama is free | Gold-300 | hours local |
| 16 | Language-stratified metrics (bn vs en) for all five | PLANNED; needs only prediction files + a language column (`baselines.detect_language` provided) | — | predictions | minutes |

## What the existing evidence already supports
* Fine-tuning XLM-R beats the frozen-embedding linear head by **+11.0 / +10.0 / +6.4 points** (relevance macro-F1 / event-type micro-F1 / evidence macro-F1) on the same single split (VERIFIED as recorded; single seed, no CI).
* It does **not** yet support: a claim that the conditioned evidence model beats an unconditioned one (ablation not run and the shipped model is unconditioned), a claim about the cascade, or any gold-label claim.

## Recommended minimal ablation table for the paper
Rows: rule keywords · TF-IDF+LR · MiniLM+LR (have) · XLM-R FP32 · XLM-R INT8. Columns: F1 (silver test, with CI), F1 (Gold-300, per language), CPU latency/throughput. Evidence: BM25 · unconditioned · conditioned · shipped; plus oracle-evidence headroom for NER/RE.

## Update after the root-folder intake
* #12 INT8 latency: **done** (`22` §5; INT8 only; FP32/PyTorch still pending). The single Drive number `pytorch_cpu_ms = 166.2` has no recorded configuration.
* Item 7 (pair vs single-sentence) concerns the *lineage-B* checkpoint; the published model is pair-input (INFERRED).
* New real-data comparisons now available: language-sliced relevance/event-type (22 §3); e2e corrected vs legacy (09 §7).
