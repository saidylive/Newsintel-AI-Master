# 00 — Executive summary: preprint v0.2 evidence recovery

**Scope.** Audit of `saidylive/Newsintel-AI-Master` at commit `a34edb4` (2026-08-11) for a preprint. **The corpus, checkpoints, LLM call logs and training logs are not in the checkout.** After the static audit the author supplied the Drive `reports/generic` folder; its 19 files verified the six headline metrics at 4 d.p. and allowed partial recomputation from raw predictions/confusion counts (`20_DRIVE_INTAKE_RECONCILIATION.md`). Everything else is still "verified as recorded" at best; remaining Drive items are in `17`.

## What is solid (VERIFIED as recorded)
* The data funnel: 713,239 canonical (98.5% Bengali) → 685,214 cleaned → 46,110 prefiltered → 10,938 Pass-1 → 7,210 target articles → 9,197 Pass-2 events → 8,935 verified → 8,351 incidents.
* The teacher was a **mixture** (Qwen2.5-7B local, Qwen2.5-14B-AWQ on A100, Llama-3.3-70B/3.1-8B via OpenRouter); logged cost **$0.364**. It was not "Groq Llama-3.1-8B + 70B fallback" as README/CLAUDE.md say.
* Fine-tuned XLM-R beats a frozen-embedding+LR baseline by +6 to +11 F1 points on the same silver split (single seed).
* Pipeline hygiene: 97.15% span-resolution, 87.0% location resolution (both string-match rates, not accuracy).
* Tooling and tests: 461 tests pass in a minimal environment (8 fail only for absent optional packages); 76 new tests for the new tools pass.

## What the audit found that changes the paper
1. **No human gold anywhere**; every metric is agreement with a heterogeneous LLM teacher; teacher confidence is saturated (≈1.0), so the 0.7 fallback router never worked.
2. **Two unreconciled result lineages** for relevance / event-type / evidence: README/registry (relevance F1 0.917 @0.0982; event-type macro-F1 0.884) vs Aug-11 INT8 rescoring (0.9074 @0.81; 0.9587). Held-out sizes differ (3,218 vs 4,038). Which lineage trained the published bundles is unresolved.
3. **Leakage risks (no leakage-free claim possible):** row-level splits for relevance/event-type/NER/RE; exact-hash-only dedup; thresholds selected on the rows later reported; no incident/source control; unreviewed random negatives.
4. **The end-to-end 0.132 / 0.032 / 0.016 are evaluator-artefact dominated**: English LLM-silver strings vs Bengali predictions, relation gold the predictor cannot emit, crop_report unpredictable by a 3-class model, seven silver fields never scored. They evaluate a notebook glue pipeline, not the five models composed. A corrected evaluator exists; its real-data result is pending.
5. **The "target-conditioned" evidence selector** was trained/scored on single sentences; the registry's text-pair claim is unsupported.
6. **Prefilter recall is 89.4%** (160/179): about 1 in 10 teacher-positive articles never reaches the pipeline.
7. v0.1 numbers without origin: ≈758,000 and 38,120 (not found anywhere); "6,583 stage-04" is actually the relevance positive count of an older Pass-1 snapshot (true stage-04 = 7,210).
8. Efficiency (latency, memory, INT8-vs-FP32), training time and per-language metrics (except evidence bn-F1 0.588) have **never been measured**.

## What was built (all new files; nothing existing edited; nothing committed)
`ml/evaluation/e2e_v2.py` (corrected e2e evaluator, legacy arithmetic preserved), `audit_leakage.py`, `baselines.py`, `bench_inference.py`, `gold300/` (blinded sampling/export/validation/agreement/adjudication/gold-only evaluation), tests `tests/test_{e2e_v2,audit_leakage,baselines,bench_inference,gold300_*}.py` — 76 tests, synthetic fixtures only.

## Recommended path to a submittable preprint
1. Supply Drive items M01–M04 (P0) → recompute and reconcile all metrics, thresholds, lineages.
2. Re-split by near-duplicate/incident, calibrate on validation, re-score; run `audit_leakage`, `e2e_v2`, `bench_inference`.
3. Run **Gold-300** (≈ 60–100 person-hours, ESTIMATE) on a frozen system; report per-language results with CIs.
4. Write the paper as a *distillation + honest weak-supervision evaluation* study (positioning in `19` §10).

Package map: `20` Drive-intake reconciliation · `21` Colab runbook · `drive_results/` aggregate tables · `01` repo · `02/03` data · `04` silver protocol · `05/06` models/configs · `07/08` results · `09/10` e2e/errors · `11` leakage · `12` compute · `13` Gold-300 · `14` baselines · `15` reproducibility · `16` limits/ethics · `17` missing/experiments · `18` manifest · **`19` context transfer** · `figures/` · `_agent_notes/`, `_build/`.

## Update after the Drive `reports/generic` intake (see `20_DRIVE_INTAKE_RECONCILIATION.md`)
* **All six v0.1 numbers reproduce at 4 d.p. from the Drive files** (relevance F1 0.916614; event-type macro-F1 0.884117; evidence pooled F1 0.686507, in-domain 0.596; NER 0.840719; RE 0.781960), and relevance/evidence/RE were independently **recomputed** from confusion counts / raw predictions.
* **38,120** is the student pipeline's event-typed article count (46,107 → 39,346 → 38,120); the published relevance/event-type runs used 3 epochs, batch 16, lr 2e-5 (not the repo's current defaults).
* **Caveats the data exposed:** the NER test is ≈ 82% WikiANN with Bengali news essentially unevaluated; the evidence in-domain slice is 82.6% Bengali with precision < 0.5; the relevance test is Pass-1 rows only (n=1,124) and the gate passes 85% of prefiltered articles; RE macro-F1 averages 14 classes (5 of 19 have no test support).
* **E2E scores are artefact-dominated *and* hide a real gap:** 94% of location errors are English-gold vs Bengali-prediction; 49% of field errors are missing predictions (deaths 69%, injuries 90%, affected 98% missing).
* Still open: ≈758k origin, weights/configs/thresholds, split files, `llm_calls.jsonl`, ONNX benchmark, Gold-300.

## Update after the root-folder intake (see `22_ROOT_FOLDER_INTAKE.md`; supersedes earlier bullets where they conflict)
* **Lineage resolved:** the published bundles are lineage A; the seed-13 splits reconstruct the published relevance test set exactly (748/376) and the event-type step counts. Relevance F1 **0.917** and event-type macro-F1 **0.884** were **independently reproduced** (0.9176 / 0.8845 from cached scores) and now carry language/source breakdowns: **Bengali ≫ English** (relevance F1 0.934 vs 0.737; event-type 0.893 vs 0.807).
* **Leakage quantified on real splits:** RE — 97.1% of test pairs' sentences occur in training; NER — 17.4% of test sentences duplicate training (duplicates score F1 0.953 vs 0.813); relevance — 0 exact duplicates, 9 near-duplicate pairs; evidence — document-clean.
* **Silver data profile:** 685,214 cleaned articles (bn 98.4%, 2007–2025); the Pass-1 sample (11,240) is source-ordered with **no Prothom Alo**, teacher event rate **bn 78% vs en 27%**, **35% of labels without a logged teacher**, teacher base rates 58.6%–91.1%; 8.8% of all LLM calls errored; total 26,854 calls, $0.364.
* **End-to-end on real data:** legacy scoring reproduces 0.772/0.132/0.032/0.016 exactly; corrected (relaxed, provisional) **0.780 / 0.320 / 0.282 / 0.247**; remaining weaknesses are genuine (death_count recall 0.17, injury 0.23, location over-generation, event recall 0.72 from one-event-per-article design).
* **Efficiency measured:** INT8 bundles 278–279 MB; 24–28 ms per 128-token sentence (55–66 ms at 256) on a 4-vCPU Xeon; ≈ 0.89 GB RSS.
* **Open:** Gold-300; FP32 comparison; training runtimes; manual review of the relaxed-matching evaluator; event-type near-duplicate audit; publication-time NER revision (`cb9d7a923e269` vs `c2d3e275106dc`).
* **INT8 accuracy:** running the shipped INT8 graphs on the full published test splits: relevance F1 0.9155 (FP32 0.9166), event-type macro-F1 0.8796 (FP32 0.8841) — quantisation costs ≤ 0.5 points on these two models.
