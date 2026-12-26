# Article-level retraining kit (relevance / event_type / evidence) — agent notes

Status: **code written + SMOKE_ONLY tested on CPU with a random tiny XLM-R; no GPU run exists; no result here is a result.**

## Files
- `ml/training/retrain_v3_articles.py` — trainer (`--task relevance|event_type|evidence`)
- `ml/evaluation/analyze_retrain_articles.py` — per-language / per-source / per-class tables + grouped-bootstrap CIs
- `research_reports/preprint_v0.4/_build/build_colab_joint.py` → `notebooks/retrain_v4_joint_colab.ipynb` (PENDING)
- `tests/test_retrain_v3_articles.py` (synthetic)

## Commands
```
python -m ml.training.retrain_v3_articles --task relevance  --splits $V4/splits_joint/relevance  --out $V4/retrain/relevance_joint_<stamp>
python -m ml.training.retrain_v3_articles --task event_type --splits $V4/splits_joint/event_type --out $V4/retrain/event_type_joint_<stamp>
python -m ml.training.retrain_v3_articles --task evidence   --splits $V4/splits_joint/evidence   --out $V4/retrain/evidence_joint_<stamp>
python -m ml.evaluation.analyze_retrain_articles --task <t> --run <run dir> --test-file <private test.jsonl> --out analysis.json --csv analysis_tables.csv
```
`--splits` = a directory with `train.jsonl valid.jsonl test.jsonl`. Hold-outs: point it at `$V4/splits_joint/holdouts/<H1_source|H2_language_source|H3_temporal>/<relevance|event_type>`.
Flags `--epochs --batch-size --lr --max-length --seed --num-workers` override the recipe (recorded in `frozen_config.json`); `--max-rows`/`--tiny` are smoke only.

## Expected GPU runtimes (ESTIMATES, not measured; real values go to `run_environment.json`)
relevance ~10–25 min, event_type ~10–25 min (≈9k articles x 3 epochs, batch 16, L4/A100); evidence ~30–90 min (≈10^5 pairs x ≤5 epochs, batch 256, early stopping).

## Output schemas (run dir)
| file | content |
|---|---|
| `frozen_config.json` / `.sha256` | recipe, resolved precision, row counts, input sha256, git commit; written BEFORE training |
| `thresholds.json` | thresholds from VALIDATION only (`selected_on: valid`, `test_used: false`); relevance: `relevance.{threshold, recall_floor, floor_reachable, validation_precision/recall_at_threshold}`; event_type: `thresholds{label}`, `validation_f1_at_threshold`; evidence: fixed 0.5 |
| `validation_predictions.jsonl`, `test_predictions.jsonl` | `{row, gold, prob, pred}` (event_type: lists of 3). `row` = line index in the split file (stays valid when crop-only rows are dropped). No text |
| `metrics.json` | `status` (SMOKE_ONLY / RETRAINED_UNREVIEWED), `validation`, `test` (relevance P/R/F1/ROC/PR-AUC/confusion; event_type per-label + macro/micro + is_event; evidence pooled + per-source F1/AUC + ranking recall@1/3/5, MRR, nDCG@5 overall and per source), `runtime_weights` |
| `run_environment.json` | versions, GPU name/memory, wall time, peak GPU/host memory, best checkpoint, epochs completed, `checkpoint_sha256` |
| `model_manifest.json` | labels, thresholds, max_length, input kind/template, precision, frozen-config + checkpoint + input hashes (for model-card regeneration) |
| `TEST_LOCK` | created atomically before the single test pass |
| `analysis.json`, `analysis_tables.csv` | analysis output: `value`, `ci95`, `n`, support, `low_support(<10)` per slice |

## Recipe replication (original file:line)
- relevance: class-weighted CE `n/(2*bincount)` (`train_event_detector.py:200-209`); selection F1 on argmax (`:213-215`, `:241`); threshold = highest validation threshold with recall ≥ 0.97, `rec[:-1]`, fallback 0.5 (`:265-275`); test at `>= threshold` (`:287`).
- event_type: labels accident/disaster/crime from `has_*` (`train_event_classifier.py:112,135`); crop-only rows dropped (`:136-138`); BCE `pos_weight=min(neg/max(pos,1),10)` (`:219-237`); selection macro-F1 at 0.5 (`:241-245,271`); per-label threshold = first argmax of validation F1 over `linspace(0.1,0.9,33)`, 3 dp (`:297-305`).
- evidence: pair `type|target|need|event` + sentence (`train_evidence_selector.py:136-137,157-161`); class-weighted CE (`:185,209`); inverse-source-frequency `WeightedRandomSampler`, n samples with replacement (`:193-221`); EarlyStopping patience 2, metric F1 (`:262,273`); warmup 0.06 (`:253`); test at 0.5 (`:287`); ranking recall@k/MRR/nDCG@5 over valid units (≥1 positive, ≥2 sentences) (`:319-339`).

## Divergences
1. relevance/event_type hyper-parameters follow the PUBLISHED values (3 ep, batch 16, lr 2e-5, fp16, no warmup — `05_RETRAINING_CONFIGS.json`), NOT the in-file CFG / `ml/configs/*.yaml` (5 ep, batch 64, lr 3e-5, bf16, warmup 0.06). Flagged in `frozen_config.json`.
2. Splits are read from the materialised joint files (not re-split inside the script).
3. Sampler gets a seeded generator (original used the global RNG) — reproducibility only.
4. `warmup_ratio` is passed as `warmup_steps=<float>` on transformers ≥ 5 (field removed); same semantics.
5. Datasets are plain torch datasets (no `datasets.map`); `save_total_limit=2`.
6. Evidence ranking unit kept as the original `(document_id, target_type, target)`; the analysis bootstraps over `document_id`.
7. Test-time threshold for evidence stays 0.5 (original); nothing is tuned for evidence.
