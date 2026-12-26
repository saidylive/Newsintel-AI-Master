# FP32 (PyTorch) vs dynamic INT8 (ONNX Runtime): accuracy and latency of the five PUBLISHED models (v0.4)

Status: RECOMPUTED in this container. Models are the published lineage-A checkpoints on their ORIGINAL test sets; nothing here is a leakage-controlled result.

## 1. Accuracy (same tokenizer, thresholds fixed from the published manifests; no tuning)

| Task | Metric | FP32 | INT8 | INT8-FP32 | Prediction agreement | n | Test rows used | Published (historical) |
|---|---|---|---|---|---|---|---|---|
| relevance | f1 | 0.9166 | 0.9149 | -0.0017 | 0.984 (rows) | 1124 | full test set | 0.9166 |
| event_type | macro_f1 | 0.8841 | 0.8773 | -0.0068 | 0.9914 (rows x labels) | 1119 | full test set | 0.8841 |
| evidence | f1 | 0.6781 | 0.6697 | -0.0084 | 0.8823 (rows) | 3000 | seeded subsample (seed 13) | 0.6865 |
| ner | entity_f1 | 0.8295 | 0.8134 | -0.0161 | 0.9774 (tokens) | 1500 | seeded subsample (seed 13) | 0.8407 |
| re | macro_f1_present_classes | 0.9195 | 0.8966 | -0.0229 | 0.97 (rows) | 3000 | seeded subsample (seed 13) | 0.7820 (macro over all 19 labels) |

Readings:
- **FP32 reproduces the published numbers** on the full test sets: relevance 0.9166 and event type 0.8841 (exact to 4 d.p.), which also confirms the threshold/label wiring used here.
- Evidence (3,000-pair subsample), NER (1,500 sentences) and RE (3,000 pairs) use a seeded random subsample, identical for both backends, because full FP32 on 4 CPU cores was impractical in this session; their FP32 values (0.6781, 0.8295) differ from the full-test historical values (0.6865, 0.8407) by sampling error, not by a model difference. RE macro-F1 here is over the classes present in the subsample (not comparable with 0.7820).
- INT8 costs 0.2 to 1.6 points of the headline metric: relevance -0.0017, event type -0.0068, evidence -0.0084, NER -0.0161, RE macro-F1 -0.0229 (accuracy 0.9377 -> 0.9293, -0.0084). NER and RE are the most quantisation-sensitive. These are single-sample differences with no confidence intervals; the subsample sizes mean differences below about 0.01 are not distinguishable from sampling noise.
- Backends disagree on 1.6% (relevance), 0.9% (event, label-level), 11.8% (evidence), 2.3% (NER, tokens), 3.0% (RE) of predictions.

## 2. Latency (machine otherwise idle during these runs; shared cloud VM)

Method: `ml.evaluation.bench_inference`; synthetic token ids of exactly 128 tokens (tokenisation excluded), 5 warm-up runs, 30 timed repetitions, median/p95, 4 threads, ONNX Runtime 1.29.0 (CPUExecutionProvider) vs PyTorch 2.16.0 + transformers 5.27.1 eager FP32, Intel Xeon @ 2.30 GHz, 4 vCPU (shared cloud VM), one process per model.

| Model | batch | INT8 median ms | INT8 p95 | FP32 median ms | FP32 p95 | speed-up |
|---|---|---|---|---|---|---|
| relevance | 1 | 19.2 | 19.4 | 53.8 | 55.3 | 2.81x |
| relevance | 8 | 103.5 | 106.5 | 318.1 | 347.7 | 3.07x |
| event_type | 1 | 19.0 | 19.4 | 54.7 | 87.6 | 2.89x |
| event_type | 8 | 106.5 | 113.7 | 336.6 | 445.6 | 3.16x |
| evidence | 1 | 19.1 | 19.7 | 54.0 | 56.1 | 2.82x |
| evidence | 8 | 105.3 | 108.3 | 308.9 | 317.0 | 2.93x |
| ner | 1 | 19.0 | 19.4 | 53.1 | 57.0 | 2.80x |
| ner | 8 | 109.2 | 116.5 | 335.5 | 339.3 | 3.07x |
| re | 1 | 19.1 | 19.5 | 54.2 | 57.0 | 2.83x |
| re | 8 | 105.5 | 106.5 | 302.5 | 330.0 | 2.87x |

Readings:
- INT8 is about 2.8x faster than FP32 at batch 1 (about 19 ms vs 54 ms per 128-token input; range 2.80-2.89x) and 2.87-3.16x at batch 8 (about 105 ms vs 300-340 ms) on this CPU. The INT8 graph file is ~279 MB vs ~1.1 GB FP32 safetensors.
- Reruns: NER and evidence were measured twice because their first-pass rows were outliers (NER INT8 batch 1 = 25.7 ms; evidence FP32 batch 8 = 611 ms). The reruns (19.0 ms; 309 ms) agree with the other models, so the first-pass values were run-to-run noise on the shared VM. First-pass files are kept as `latency_first_pass_*.csv`; the table uses the reruns. Residual run-to-run variation on this VM is therefore at least ~30%, so quote the speed-up as 'about 3x', not as a precise ratio.
- The earlier recorded 24-28 ms (v0.2) came from a different, partly loaded run; cite this table, with the CPU, thread count and the note that tokenisation is excluded.

- Cached vs uncached processing and full-pipeline CPU throughput were NOT measured here (PENDING).

## 3. Files
`fp32_vs_int8/summary.json`, `fp32_vs_int8.csv`, `<task>_{fp32,int8}.json` (metrics, runtime, parameter counts; no text), `latency_cpu_4threads.csv`; code `ml/evaluation/fp32_vs_int8.py` (+ `bench_inference.py`).
