# Remaining GPU experiments: exact Colab sequence and priorities (v0.4)

All times are ESTIMATES scaled from the measured NER/RE run (NVIDIA L4, 23 GB; NER 2 epochs 530 s; RE 2 epochs 1,435 s). Nothing below has been run unless stated. Never tune on test: every script writes its thresholds from validation and locks the test split after one evaluation.

## Before every session
1. Runtime: GPU (L4/A100/T4). Do not mix other notebooks in the same runtime.
2. Drive must contain `MyDrive/newsintel-ai/` (original data, read-only) and will receive `MyDrive/newsintel-ai-v4/` (all new outputs; the scripts refuse a non-empty output folder).
3. Notebook: `research_reports/preprint_v0.4/notebooks/retrain_v4_joint_colab.ipynb` (23 cells). Run cells top to bottom; if the runtime restarts, rerun the setup and path cells before anything else (variables are lost).
4. After each training cell, send me only the files in `newsintel-ai-v4/retrain/share/` (no text, no weights).

## Priority order
| P | Experiment | Cells | Est. GPU time (L4) | Why now |
|---|---|---|---|---|
| 1 | Joint-split post-materialisation audit (CPU, 2-5 min) | 4-8 | 0 | must show 0 FAIL / 0 cross-task contamination before any GPU time |
| 2 | **Relevance** on joint split (3 epochs, batch 16, lr 2e-5, ~9k train articles, len 256) | relevance | ~10-15 min | cheapest; headline cascade component |
| 3 | **Event type** on joint split | event_type | ~10-15 min | same |
| 4 | **Evidence** on joint split (5 epochs, batch 256, len 192, ~111k rows) | evidence | ~40-70 min | largest; needs bf16 (A100 faster) |
| 5 | Holdout H1 source (relevance + event type) | holdout cells | ~25-30 min | source-independent generalisation |
| 6 | Holdout H2 language/source | holdout cells | ~25-30 min | known-source-only analysis uses the CPU sensitivity file |
| 7 | Holdout H3 temporal | holdout cells | ~25-30 min | confounded design; report with caveat |
| 8 | Seed repeats (3 extra seeds) for relevance, event type, NER, RE | duplicates of 2, 3, NER, RE | ~2.5-3 h | variance estimates; do last |
| 9 | NER/RE FP32-vs-INT8 on the new checkpoints | after export | ~15 min | needs ONNX export of the new models |

Total for priorities 1-7: about 2-3 GPU hours. Priority 8 adds about 3 hours.

## What each run records (verify after the run)
`frozen_config.json` + `.sha256` (written before training), `run_environment.json` (GPU name/memory, runtime, peak memory, versions), `thresholds.json` (validation only), `metrics.json`, `test_predictions.jsonl` (row index, gold, prob; no text), `TEST_LOCK`. Compare `frozen_config.sha256` with a fresh hash of `frozen_config.json` after download.

## Human-dependent tasks (not GPU)
Two-reviewer scorer validation (100 cases), Gold-300 annotation (decisions in `GOLD300_DECISIONS_FOR_APPROVAL.md`), Bengali NER 300-sentence annotation. Zero judgments or annotations exist.

## Notebook safeguards (v0.4 joint notebook)
- The notebook pins the exact code revision (`git rev-parse HEAD` must equal the pinned sha, and the working tree must be clean) and refuses to run if it was generated without a pin.
- Section 0-2 are fail-fast: every shell step goes through a helper that raises on a non-zero exit (git clone/checkout, `pip install`, materialisation, audit), the GPU must be visible, and the audit result is asserted: `contaminated_articles == 0` and no article in more than one partition within a task. Only then `PREFLIGHT_OK` becomes True; `train()` asserts it, so no GPU training cell can run after a failed preflight.
- Measured on the real data here (not on Colab): the audit reports 0 contaminated articles for the joint split (v3: 2,366). This is a measured cross-task result, not a leakage-free claim.
- Run order in the notebook: relevance, event type, evidence, per-language/source/class analysis, sanitised export, H1, H2, H3, extra seeds (optional).
