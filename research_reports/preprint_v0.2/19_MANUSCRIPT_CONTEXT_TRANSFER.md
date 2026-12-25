# 19 — Manuscript context transfer (standalone)

> **Reading order:** §14 (root-folder intake, latest) > §13 (reports/generic intake) > §1–12 (static audit). Where they conflict, the later section wins. Items superseded by §14 are listed there.

**Audience:** another AI assistant (or co-author) completing the NewsIntel AI preprint **without repository access**. Everything needed is here; nothing may be added from memory.
**Snapshot:** repository `saidylive/Newsintel-AI-Master`, commit `a34edb49dbd99d6f91d325ebfeccdb3842ba87f3` (2026-08-11); audit date 2026-12-25. **The author has since supplied the Drive folder `reports/generic`; §13 (authoritative) and `20_DRIVE_INTAKE_RECONCILIATION.md` record what it verified. Where §13 conflicts with an earlier row, §13 wins.** Remaining Drive items are listed in `17`.

## 0. Rules of engagement

1. **Status classes** — VERIFIED-FILE: read from a Drive report file; RECOMPUTED: recalculated from raw predictions/confusion counts; VERIFIED: seen in a primary artefact (code, config, git history, executed-notebook output) *as recorded*; **no number here was reproduced by re-execution**. HISTORICAL UNVERIFIED: stated in docs/README/v0.1, source file absent. INFERRED: derived by arithmetic/code defaults. MISSING: not recoverable. PLANNED: not done.
2. **Never write** "accuracy on Bangladeshi news", "leakage-free", "human-annotated", "end-to-end F1", "target-conditioned evidence selection" (the scored checkpoint is single-sentence), or "Groq Llama-3.1-8B teacher". **Never cite** ≈758,000 articles or 38,120 records (no origin found).
3. **Write** "agreement with an LLM-teacher ensemble (silver labels)". Report each metric with its lineage and split. Bengali results are weaker/unmeasured.
4. Paid-LLM calls (Groq/OpenAI/Anthropic/OpenRouter) need the author's explicit approval and a cost estimate each time; local Ollama is free.

## 1. The system in one paragraph (VERIFIED, code read)

NewsIntel AI turns Bengali and English Bangladeshi news into structured, source-cited public-safety events (accident, disaster, crime; crop_report in the teacher only). An **LLM teacher pipeline** (build time) classifies articles (Pass-1) and extracts typed events (Pass-2) from a prefiltered corpus, verifies quoted evidence spans, geocodes against a bundled GeoNames-Bangladesh gazetteer, normalises numbers and clusters reports into incidents. Five **`xlm-roberta-base` students** (event detector, multi-label event classifier, evidence-sentence selector, 11-type NER, 19-relation extractor) were fine-tuned on silver labels, exported to ONNX and dynamically INT8-quantised (`quantize_dynamic`, QInt8), and published to Hugging Face for CPU serving with no LLM at run time. Surrounding software: FastAPI/PostgreSQL/Celery backend, Next.js dashboard, registry contract (`model_registry.yaml`) checked in CI. Code Apache-2.0; weights CC-BY-NC-4.0. Models: `saidylive/newsintel-{relevance,event-type,evidence,ner,re}` (revision tags `c549c9b441a7c`, `cf651b4757647`, `c749dd7cf2726`, `c2d3e275106dc`, `c3350e03a50db`).

## 2. Data facts (claims table)

Columns: claim · value · source artefact · dataset/stage · calc/method · status · limitation.

| # | Claim | Value | Source artefact | Stage / dataset | Method | Status | Limitation |
|---|---|---|---|---|---|---|---|
| D1 | Canonical articles | 713,239 (en 10,845; bn 702,394) | `notebooks/staging/02_clean_dedup` output | multi-source Kaggle merge | notebook print | VERIFIED | 98.5% Bengali; per-source counts MISSING; licences unrecorded |
| D2 | Cleaned articles | 685,214 | same | cleaning | 713,239 − 27,639 short(<50 words) − 386 dup body-hash − 0 empty | VERIFIED | exact-hash dedup only; near-duplicates retained |
| D3 | Prefilter survivors | 46,110 rows (46,107 unique ids) | `02b_prefilter`, `02c`, `colab_build_classifiers` | Stage A keyword ∪ embedding ∪ heuristic | cosine 0.60 en / 0.72 bn, MiniLM-L12-multilingual | VERIFIED (3-row gap INFERRED = duplicate ids) | cut 93.3% |
| D4 | Prefilter recall vs teacher labels | 89.4% (160/179); specificity 63.9% (621/972) | `02b_prefilter` output | 1,151 earlier Pass-1 labels | TP/(TP+FN) | VERIFIED | pre-selected, non-random reference; notebook warns "<95%" |
| D5 | Pass-1 classified (final) | 10,938 (23.7% of survivors); no_event 3,728 (34.08%) | `03`, `04`, `12_evaluation` | LLM Pass-1 | counts | VERIFIED | not a random sample; language/source mix MISSING |
| D6 | Target-event articles | 7,210 (accident 2,329; disaster 1,321; crop 57; crime 3,530; 27 multi-type) | `04_pass1_review` | filter | counts | VERIFIED | earlier snapshots: 6,584 of 10,188 |
| D7 | "6,583 Stage-04 retained" (v0.1) | = positives of the relevance training set built from a 10,088-row Pass-1 snapshot | `colab_build_classifiers` (16,088 = 6,583 + 9,505) | relevance lineage B | arithmetic | INFERRED | not a final stage-04 count; fix v0.1 text |
| D8 | Pass-2 events | 9,197 (accident 3,403; disaster 1,386; crop 61; crime 4,347) | `08_verification` | LLM Pass-2 | counts | VERIFIED | silver |
| D9 | Verified events | 8,935 (passed 8,916 + 19 warn); dropped 262; span-resolution 97.15% | `08_verification`, `12_evaluation` | verification | quote found in article | VERIFIED | checks quote existence, **not field correctness** |
| D10 | Incidents | 8,351 (3,095 / 1,201 / 60 / 3,995; 467 multi-member) | `11_clustering`, `13_promotion` | clustering | key (type, subtype, geo_id, date) | VERIFIED | deterministic rule, no human check |
| D11 | Location resolution | 87.03% of 8,218 attempted (exact 6,495; fuzzy 657; unresolved 1,066: foreign 349, low-coverage 385, no-match 332) | `12_evaluation` | GeoNames BD | counts | VERIFIED | gazetteer match ≠ correct district |
| D12 | Numbers located in article body | 2.0% | README | numbers stage | — | HISTORICAL UNVERIFIED | denominator MISSING |
| D13 | Relevance set (lineage B) | 16,088 (0: 9,505; 1: 6,583); train 12,870 / test 3,218 | `colab_build_classifiers` | distill task1 | random 80/20 | VERIFIED | 6,000 random unreviewed easy negatives; **notebook source says 20,000** |
| D14 | Relevance set (HEAD rescoring) | 4,038 test rows (≈ 20,188 total: 10,188 Pass-1 + 10,000 random negatives, seed 42) | commit a34edb4; `train_t1_relevance` | task1 v2 | ceil(0.2 × 20,188) | INFERRED | which dataset trained the published bundle: UNRESOLVED |
| D15 | Event-type set | 6,532 articles (accident 2,123; disaster 1,212; crime 3,218); train 5,225 / test 1,307 | `colab_build_classifiers` | task2 | 80/20 random | VERIFIED | no negative articles; ≈ 21 multi-label |
| D16 | Evidence set | train 73,821 / test 18,475 sentences | `colab_build_classifiers` | task3 | GroupShuffleSplit by article | VERIFIED | ≤ 25% positives by construction (negatives capped at 3× positives) |
| D17 | NER test supports | LOCATION 2,759; ORG 2,302; PERSON 2,284; VEHICLE 527; CRIME_TYPE 298; DISASTER_TYPE 249; NUMBER 131; DATE 105; CROP 32; QUANTITY 1 | `docs/models/evaluation-status.md` | NER test | — | HISTORICAL UNVERIFIED | weak/silver + WikiANN; FACILITY unreported |
| D18 | RE test | 12,373 pairs; NO_RELATION 7,148 (57.8%) | same | RE test | — | HISTORICAL UNVERIFIED | 12 of 19 classes documented |
| D19 | Evidence domain slice | n = 7,555 | same | evidence eval | — | HISTORICAL UNVERIFIED | blended set composition MISSING |
| D20 | Silver heterogeneity | ≥ 4 teacher models (see §3) | dashboard output | Pass-1/2 | call counts | VERIFIED | no per-row teacher column |

## 3. Silver-label facts

| # | Claim | Value | Source | Status | Limitation |
|---|---|---|---|---|---|
| S1 | Teacher calls (logged) | ollama qwen2.5:7b-instruct 11,840; openrouter llama-3.3-70b 992; ollama llama-3.1-8b 200; openrouter llama-3.1-8b 100; groq 70b 9; ollama gpt-oss:20b 6; router 2; openrouter free 70b 1 (sum 13,150) | `99_cost_quality_dashboard` | VERIFIED | README's "26,857 calls" not reproduced (INFERRED: counts cache/retry log lines) |
| S2 | Teacher cost | $0.359567 + $0.004506 = **$0.364** | same | VERIFIED | excludes local compute |
| S3 | Additional teacher | Qwen2.5-14B-Instruct-AWQ on Colab A100-80GB via vLLM (resumed after 6,188 done) | `colab_pass1_pass2_vllm` | VERIFIED | calls/latency MISSING |
| S4 | Prompting | zero-shot; JSON-schema constrained; body truncated to 6,000 chars; one verbatim evidence sentence; Pass-2 translates `location_text`, `event_date_text`, `summary` to **English**; evidence stays in Bengali; temperature 0.0 (Ollama default) | `newsintel_staging/llm/prompts/*`, `ollama_client.py:119` | VERIFIED | temperature/seed for OpenRouter/vLLM MISSING |
| S5 | Confidence saturation | Pass-1 mean confidence 0.985–0.995, median 1.0; 2 disaster events < 0.7 | `12_evaluation` JSON | VERIFIED | self-reported; router (threshold 0.7) practically inactive (2 calls) |
| S6 | Human verification | none | repo-wide | VERIFIED (absence) | Gold-300 planned |
| S7 | Evidence labels | positive if overlap ≥ 0.6 with an LLM quote or (type trigger ∧ extracted count/location/date); negatives ≤ 3× positives | `colab_build_classifiers` cell 14 | VERIFIED | location/date arm matches English strings ⇒ cannot fire on Bengali sentences (INFERRED) |
| S8 | NER/RE labels | WikiANN (+MultiCoNER if available) + silver Pass-2 rows + gazetteer "weak-dict" sentences (≤ 5,000); RE: silver + Re-DocRED/SemEval, negatives 2:1 | `prepare_ner_dataset.py`, `prepare_re_dataset.py` | VERIFIED (code) | realised counts MISSING |

## 4. Model and training facts

All five: `xlm-roberta-base` (~278 M parameters, INFERRED; revision unpinned, MISSING); bf16 on Colab-class GPU (L4 per comments, INFERRED); optimizer/scheduler/weight decay are HF defaults (AdamW, linear, 0.0; INFERRED); training time and epochs completed MISSING. ONNX: opset 14, legacy exporter, dynamic INT8 weights (VERIFIED, `export_onnx.py:89-101`). Full table: `06_TRAINING_CONFIGS.json`.

| Model | Configured (code) | Documented historical | Discrepancy |
|---|---|---|---|
| Relevance | 5 ep, bs 64, lr 3e-5, warmup 0.06, len 256, seed 13, weighted CE, 80/10/10 stratified, threshold = highest val threshold with recall ≥ 0.97 | 3 ep, lr 2e-5, threshold 0.0982 | UNRESOLVED (env override or doc error) |
| Event type | 5 ep, bs 64, lr 3e-5, len 256, seed 13, BCE `pos_weight` cap 10, best = macro-F1 | 3 ep; thresholds acc 0.675 / dis 0.75 / crime 0.55 | UNRESOLVED |
| Evidence | 5 ep + early-stop patience 2, bs 256, lr 5e-5, len 192, seed 13, source balancing; caps Re-DocRED 1,000 docs, FEVER 4,000, HotpotQA 1,500 | same | none visible |
| NER | 2 ep, bs 16, lr 2e-5, len 256, seed 13, best = seqeval F1, row-level 80/10/10 | 2 ep | none |
| RE | 2 ep, bs 16, lr 2e-5, len 256, seed 13, negatives 2:1, best = macro-F1, row-level 80/10/10 | 2 ep | none |

Labels: NER = 11 types (PERSON, ORG, LOCATION, DATE, NUMBER, QUANTITY, VEHICLE, CROP, DISASTER_TYPE, CRIME_TYPE, FACILITY) → 23 BIO tags; RE = 19 relations (NO_RELATION, OCCURRED_IN, OCCURRED_ON, INVOLVES_PERSON/ORG/VEHICLE, HAS_DEATH/INJURY/DAMAGE/AFFECTED_COUNT, HAS_CROP, HAS_PRODUCTION_AMOUNT, HAS_CRIME_TYPE, HAS_DISASTER_TYPE, ARRESTED_BY, REPORTED_BY, LOCATED_IN, PART_OF, ALIAS_OF); event type = {accident, disaster, crime}. Checkpoint `id2label` MISSING.

## 5. Results — every number with provenance

Two **lineages** exist and are not reconciled: **A** = README/registry/evaluation-status (FP32, ml/training, 80/10/10 seed 13); **B** = notebooks + HEAD commits (80/20 `random_state=0`, INT8 rescoring). All are silver agreement. Source files `reports/generic/*.json` are absent here (MISSING). Machine-readable version: `07_EXPERIMENTAL_RESULTS.csv`, `08_PER_CLASS_METRICS.csv`.

| # | Model | Metric | Value | Eval set (n) | Checkpoint / graph | Method | Status | Limitations |
|---|---|---|---|---|---|---|---|---|
| R1 | Relevance | F1 | 0.917 (v0.1: 0.9166) | held-out test, n MISSING | published A, FP32 | threshold 0.0982 chosen on validation (recall floor 0.97) | VERIFIED-FILE (Drive) | 4-d.p. value absent; precision 0.875, recall 0.963, ROC-AUC 0.957, PR-AUC 0.978 same status |
| R2 | Relevance | F1 | 0.9074 @ 0.81 (0.9057 @ 0.5) | 4,038 | INT8 ONNX | commit a34edb4; split `train_test_split(0.2, rs=0, stratify)` | VERIFIED as recorded in commit message | **threshold chosen on these same rows** (calibration run reported 0.9107 for the same threshold: unexplained); rows may overlap training rows if bundle is lineage A |
| R3 | Relevance | macro-F1 (XLM-R / linear) | 0.909 / 0.799 | 3,218 | FP32 notebook model | executed notebook | VERIFIED as recorded | single seed; random negatives |
| R4 | Event type | macro-F1 | 0.884 (v0.1: 0.8841); micro 0.897; is-event F1 0.930 | held-out test, n MISSING | published A | tuned per-label thresholds | VERIFIED-FILE (Drive) | no negative articles in data ⇒ is-event is conditional |
| R5 | Event type | micro / macro-F1 | 0.9646 / 0.9587 | 1,307 | INT8 | commit a34edb4 | VERIFIED as recorded | thresholds (0.78/0.51/0.74) chosen on the same rows; conflicts with R4 (unexplained) |
| R6 | Event type | micro-F1 (XLM-R / linear) | 0.962 / 0.862 | 1,307 | FP32 notebook | executed notebook | VERIFIED as recorded | single seed |
| R7 | Evidence | recall@1 domain / blended | 0.811 / 0.892; MRR 0.938 (blended) | 7,555 domain | published A | documented | VERIFIED-FILE (Drive) | blend inflated by FEVER/HotpotQA/Re-DocRED (R@1 0.96–0.98) |
| R8 | Evidence | pooled F1 / in-domain F1 / bn-only F1 | 0.687 (0.6865) / 0.596 (0.5961) / 0.588 | blended / 7,555 / bn slice | published A | documented | VERIFIED-FILE (Drive) | only per-language breakdown that exists |
| R9 | Evidence | F1 @ 0.5 | 0.6868 | 18,475 | INT8, scored as single sentence | commit a34edb4 | VERIFIED as recorded | text-pair input scores lower (commit: 0.654 vs 0.668, unreconciled with 0.6868) |
| R10 | Evidence | macro-F1 (XLM-R / linear) | 0.793 / 0.729 | 18,475 | FP32 notebook (len 128, 2 ep) | executed notebook | VERIFIED as recorded | |
| R11 | NER | entity-F1 (exact span+type) | 0.841 (0.8407); P 0.826 R 0.856; token-acc 0.944 | test n MISSING | published A, FP32, 2 epochs | seqeval | VERIFIED-FILE (Drive) | row-level split (leakage risk); weak/WikiANN labels; per-language MISSING |
| R12 | NER | per-class F1 | DISASTER_TYPE 0.970, CROP 0.935, VEHICLE 0.930, CRIME_TYPE 0.923, PERSON 0.907, LOCATION 0.821, ORG 0.773, NUMBER 0.743, DATE 0.555, QUANTITY 0.000 (n=1) | supports in D17 | same | | VERIFIED-FILE (Drive) | FACILITY missing |
| R13 | RE | macro-F1 / accuracy | 0.782 (0.7820) / 0.939 | 12,373 | published A, 2 epochs | argmax | VERIFIED-FILE (Drive) | includes NO_RELATION (F1 0.951, 57.8%); row-level split; starved classes 0.0 |
| R14 | RE | per-relation F1 | INVOLVES_VEHICLE 0.997; HAS_CRIME_TYPE 0.996; OCCURRED_IN 0.992; HAS_DISASTER_TYPE 0.980; OCCURRED_ON 0.958; NO_RELATION 0.951; LOCATED_IN 0.938; HAS_DEATH_COUNT 0.932; PART_OF 0.794; INVOLVES_ORG 0.619; HAS_CROP 0.000 (n=2); HAS_PRODUCTION_AMOUNT 0.000 (n=1) | | same | | VERIFIED-FILE (Drive) | 7 classes undocumented |
| R15 | End-to-end | type acc / field exact-match / relation F1 / location F1 | 0.772 / 0.132 / 0.032 / 0.016 | 7,012 aligned pairs | notebook-07 glue pipeline | `evaluate_all.py` vs merged Pass-2 silver | VERIFIED-FILE (Drive) | **artefact-dominated**: English silver vs Bengali predictions, unscorable relations; not an evaluation of the five models composed (see §6) |
| R16 | Baselines | relevance macro-F1 / ROC-AUC (TF-IDF, June 2026) | 0.888 / 0.961 | 1,529 | sklearn | | HISTORICAL UNVERIFIED | different sample |
| R17 | Pipeline | span-resolution 97.15%; location 87.03% | | 9,197 events; 8,218 | | | VERIFIED as recorded | not accuracy |

**Do not average, merge or choose between lineage A and B numbers.** Present both, or present none until M01–M03 of `17` are resolved. Strongest currently defensible effect: fine-tuned XLM-R > frozen-embedding+LR by +11.0 (relevance), +10.0 (event type), +6.4 (evidence) points on the same silver split (R3, R6, R10 vs linear; single seed).

## 6. End-to-end investigation (summary of `09`)
* Predictions = `pipelines/extraction_pipeline.py`: classifier scores or keyword triggers (+`"unknown"`), NER + weak dictionaries, relations from model/rule table, regex count rules; **one record per article**.
* Reference = Pass-2 silver merged per article (majority-vote type; unions of fields).
* Confirmed by code: silver categorical/location values are English (prompt instructs translation) vs Bengali surface predictions; `norm()` = NFC+lower only (no Bengali-digit/unit/inflection handling); gold relations synthesised from silver fields with numeric tails the predictor cannot produce; crop_report counted although unpredictable; 7 silver field families never scored; gazetteer district never used; evaluator macro-averages per-pair F1.
* Refuted: type-string mismatch; several predictions per article scored against one merged reference (unless duplicate ids exist).
* `ml/evaluation/e2e_v2.py` (new) = event-level alignment, normalisation, language-aware geo matching, exact+relaxed, CIs, ablation; legacy arithmetic preserved and tested. Synthetic 3-pair demo: legacy 0.667/0.000/0.000/0.000 → v2 1.0 all (SYNTHETIC; shows capability, not results). **Real old-vs-new numbers: pending Drive data.**

## 7. Leakage and validity (summary of `11`)
No leakage-free claim. Confirmed structural risks: row-level splits (relevance, event type, NER, RE); exact-hash-only dedup (no near-duplicate/syndication control); no incident/source control (467 multi-member incidents); thresholds selected on the rows later reported (calibrate → eval_bundles); unverified bundle↔split association (`eval_bundles.py` loads lineage-A bundle paths but scores on lineage-B splits); unreviewed random negatives; blended evidence evaluation. Prompt-example overlap: none (zero-shot). Tool: `ml/evaluation/audit_leakage.py` (tested on synthetic plants; real run pending).

## 8. Compute (summary of `12`)
Recorded: teacher call counts/latencies (Pass-1 mean 10.4 s, p95 24.9 s, n=7,502; Pass-2 accident mean 14.1 s, p95 62.8 s), token counts (Pass-1 in 10.58 M / out 1.27 M), A100-80GB vLLM run, mT5-small 300.2 M params on an L4 (non-published experiment). **Not recorded anywhere:** ONNX INT8 latency, throughput, memory, model size, INT8-vs-FP32 accuracy, training times, GPU hours. Benchmark harness `bench_inference.py` is ready (torch path unexecuted).

## 9. Gold-300 and baselines
`ml/evaluation/gold300/` (sampling, blinded export, offset validation, κ/α, adjudication, gold-only evaluation; 27 synthetic tests) and `baselines.py` (rule, BM25, unconditioned/conditioned evidence, oracle, abstention). **No annotations exist; no baseline was run on real data** except the recorded linear-head and TF-IDF results above.

## 10. Narrative guidance
* Positioning: *"Distilling a heterogeneous open-LLM teacher into CPU-deployable multilingual students for low-resource Bangladeshi news IE, with an honest audit of weak-supervision evaluation."* The auditing contribution (silver-vs-gold gap, artefact-dominated e2e metric, leakage risks) is as publishable as the system.
* Contributions that are **supportable now**: (i) the pipeline/design and cost (< $0.40 teacher spend; local models); (ii) distillation recipe and ONNX INT8 export with a registry contract; (iii) documented silver-label construction incl. Bengali-specific pitfalls; (iv) the evaluation-methodology audit. **Not yet supportable**: accuracy, end-to-end quality, efficiency, language-stratified claims, evidence "conditioning".
* Suggested structure: Intro · Related work (low-resource IE, weak supervision/distillation, Bengali NLP) · Data & funnel (§2) · Teacher protocol (§3) · Students (§4) · Evaluation and its limits (§5–7) · Efficiency (pending) · Gold-300 plan/results · Limitations/Ethics (`16`).
* Figures ready: `figures/fig1_data_funnel`, `fig2_teacher_mix`, `fig3_linear_vs_xlmr` (verified-as-recorded); `fig4` (conflict) and `fig5` (historical) are diagnostic only.

## 11. Remaining experiments (prioritised; details in `17`)
1. Supply `reports/generic/*`, bundle configs/thresholds, splits, predictions (P0). 2. Recompute metrics per language/source with CIs. 3. Run leakage audit; re-split by near-dup/incident; re-calibrate on validation. 4. `e2e_v2` old-vs-new. 5. CPU benchmark of INT8 bundles. 6. **Gold-300** (≈ 60–100 person-hours, ESTIMATE). 7. Baseline/ablation table. 8. Multi-seed retraining (≈ 3–6 GPU-hours, rough). 9. Crop-report extension.

## 12. Glossary of provenance pitfalls found
* 0.9166 / 0.8841 / 0.6865 / 0.5961 / 0.8407 / 0.7820 are v0.1 4-decimal values; the repo documents only their 3-decimal roundings.
* Teacher is not "Groq 8b + 70b fallback" in the executed run.
* Funnel numbers 46,107 vs 46,110, and 6,583 vs 7,210, are different snapshots/definitions, not errors.
* `docs/models/evaluation-status.md` says no ONNX benchmark exists; CLAUDE.md says no ONNX export yet; Aug-11 commits use INT8 graphs: documentation lags code.

## 13. Drive-intake update (authoritative; added after the Drive `reports/generic` folder was supplied)

**Newly verified (VERIFIED-FILE; ones marked RECOMPUTED were recalculated from raw predictions or confusion counts):**

| # | Claim | Value | Source | Eval set | Method / status | Limitation |
|---|---|---|---|---|---|---|
| N1 | Relevance F1 | **0.916614** (P 0.874848, R 0.962567, ROC-AUC 0.957097, PR-AUC 0.978104) @ threshold 0.098166 | `relevance_metrics.json`; `relevance_confusion.png` | n=1,124 (TP 720, FP 103, FN 28, TN 273; 66.5% positive) | VERIFIED-FILE + RECOMPUTED | Pass-1 rows only (no random negatives) — a different set from the 4,038-row Aug-11 rescoring; specificity 0.726 (gate flags 73.2%) |
| N2 | Event-type macro-F1 | **0.884117**; micro 0.896954; is-event F1 0.9296 (P 0.9014, R 0.9596); thresholds 0.675/0.75/0.55 | `event_type_metrics.json` | n not in file | VERIFIED-FILE | not comparable with Aug-11 0.9587 (other dataset); no negatives in training data |
| N3 | Evidence pooled F1 | **0.686507** (P 0.5927, R 0.8155; ROC-AUC 0.8942; PR-AUC 0.7820) | `evidence_metrics.json`; predictions parquet | 13,469 rows: news 7,555; Re-DocRED 2,713; FEVER 1,840; HotpotQA 1,361 | VERIFIED-FILE + RECOMPUTED | pooled over easy public data; not a domain metric |
| N4 | Evidence news-domain F1 | **0.596** (P 0.490, R 0.761, ROC-AUC 0.812); bn 0.588 (n=6,237), en 0.642 (n=1,318) | same | 7,555 (82.6% Bengali; 27.1% positive) | RECOMPUTED | precision < 0.5; news ranking (R@1 0.811, MRR 0.889) in file but NOT recomputable (no article id) |
| N5 | Evidence by source F1 / R@1 | FEVER 0.924 / 0.980; HotpotQA 0.767 / 0.930; Re-DocRED 0.806 / 0.962 | same | per source | RECOMPUTED | |
| N6 | NER entity-F1 | **0.840719** (P 0.825966, R 0.856008, token-acc 0.944144); weighted per-class F1 0.8412 | `ner_test_metrics.json`; `ner_per_label_metrics.csv` | 8,688 gold entities (support sum) | VERIFIED-FILE | **82.1% of a 1,000-sentence test sample is WikiANN** (train/validation/test pooled), 13.2% newsintel_silver, 4.7% weak_dict, 0 MultiCoNER; 19.7% Bengali, only 2 Bengali news sentences |
| N7 | NER sample recomputation | F1 0.831 overall; news-domain silver 0.791 (n=246); en 0.818; bn 0.904 (Wikipedia text) | `ner_test_predictions.jsonl` | 1,000 sentences | RECOMPUTED (own span extractor) | sample of unknown relation to full test; wide CIs; LOCATION 0.63 (n=75), DATE 0.54 (n=15) in the news slice |
| N8 | RE macro-F1 | **0.781960**; accuracy 0.939303; support 12,373 | `re_test_metrics.json`; per-relation CSV | 14 of 19 classes have test support (absent: INVOLVES_PERSON, HAS_DAMAGE_COUNT, HAS_AFFECTED_COUNT, ARRESTED_BY, ALIAS_OF) | RECOMPUTED (mean of 14 F1) | excl. NO_RELATION 0.769; two starved zero-F1 classes (n=2, n=1); new rows HAS_INJURY_COUNT 0.950 (19), REPORTED_BY 0.842 (48) |
| N9 | End-to-end | acc 0.772; field exact-match 0.132; relation F1 0.032; location exact F1 0.016 (partial 0.054); 7,012 pairs | `e2e_eval_summary.json` | 7,012 | VERIFIED-FILE | artefact-dominated (see N10) |
| N10 | E2E error anatomy | field errors 7,247: gold always English/Latin; prediction Bengali-script 42.0%, missing 49.4% (affected 97.7%, injuries 90.0%, deaths 68.7% missing), Latin-vs-Latin 8.6%. Location errors 39,016 (8,195 miss / 30,821 spurious): gold-Latin vs pred-Bengali 94.1%. Relation errors 70,527: count relations (HAS_DEATH_COUNT 2,739, HAS_INJURY_COUNT 1,359) always missed; OCCURRED_IN/ON heavily over-generated | error CSVs (aggregated) | ≈ all of 7,012 events | RECOMPUTED aggregates | the 0.132/0.032/0.016 are mostly cross-language + over-generation artefacts, **plus** a real recall gap for numeric fields |
| N11 | Published run configs | relevance 3 ep/bs16/lr 2e-5/fp16; event-type 3 ep/bs16/lr 2e-5/pos_weight_cap 10; evidence 5 ep (ES patience 2)/bs256/lr 5e-5/bf16/len 192; NER & RE 2 ep/bs16/lr 2e-5/len 256; all seed 13 | `config` blocks in the metrics files | | VERIFIED-FILE | repo script defaults for relevance/event-type (5 ep, bs 64, lr 3e-5) are NOT the published config; base revision, hardware, runtime still MISSING |
| N12 | "38,120" | = articles receiving an event type in the student-pipeline run: 46,107 → 39,346 (gate, 85.3%) → **38,120** (96.9%) | `pipeline_funnel.json` | | VERIFIED-FILE | student output count, not silver |
| N13 | Prefilter dedup | 3 duplicate article_ids removed ⇒ 46,107 unique | same | | VERIFIED-FILE | |
| N14 | Student pipeline compute | evidence 913.5 s (4.14 GB GPU), extraction 1,711.1 s (5.12 GB); 14.5 articles/s for the two GPU stages on one NVIDIA L4; stages 0–4 were cached | same | 38,120 articles | VERIFIED-FILE | PyTorch path, not ONNX INT8; no CPU/ONNX benchmark exists (`inference_benchmark.json` = `{"pytorch_cpu_ms": 166.2}` only, no context) |
| N15 | Auxiliary datasets downloaded | WikiANN bn 12,000 / en 40,000; MultiCoNER bn 30,077 / en 267,632; Re-DocRED 4,053; SemEval-2010 T8 10,717; DocRED unavailable | `01_dataset_download_report.csv` | | VERIFIED-FILE | downloaded ≠ used; MultiCoNER appears unused (INFERRED) |

**Still MISSING:** ≈758,000 origin; model weights/configs/thresholds files, split files, `llm_calls.jsonl`, pipeline parquets (language/source tables), training logs/time/hardware, ONNX bundles and any INT8 benchmark, relevance/event-type test sizes for event-type, publication of train-side files for the leakage audit, Gold labels.
**Do not use** the Aug-11 INT8 rescoring numbers (0.9074 @0.81, 0.9587, 0.6868) as the published models' results: they are on different datasets with thresholds chosen on the reported rows.
**Writing guidance update:** all six v0.1 headline numbers may be reported, each with its test-set composition (N1–N8) and the caveats above; NER must state "≈ 82% WikiANN; Bengali news not evaluated"; evidence must report the news-domain F1 0.596 (mostly Bengali) beside the pooled 0.687.

## 14. Root-folder intake (latest, authoritative) — details in `22_ROOT_FOLDER_INTAKE.md`

**Superseded statements.** (a) "Which lineage trained the published bundles is unresolved" → **lineage A** (reproduced). (b) "event-type training data has no negatives; is-event is conditional" → true only for the lineage-B distill set; the **published event-type data includes no-event negatives** (376 in test). (c) "the published evidence model is single-sentence" → withdrawn (that is the lineage-B checkpoint); the published model is pair-input (INFERRED). (d) "26,857 calls not reproduced" → reproduced (26,854 parsed +1 corrupt; the dashboard excluded 7,808 KG-datagen calls). (e) "e2e results artefact-dominated, real error unknown" → quantified below. (f) "ONNX benchmark MISSING" → measured. (g) Source/language/date tables MISSING → computed.

| # | Claim | Value | Source / method | Status | Limitation |
|---|---|---|---|---|---|
| P1 | Published relevance dataset | 11,240 Pass-1 rows (no random negatives); 80/10/10 stratified seed 13 → 8,992 / 1,124 / 1,124; test 748 pos / 376 neg = published confusion matrix | `03_pass1_results.parquet` + split reconstruction | RECOMPUTED | |
| P2 | Event-type dataset | 11,187 rows (Pass-1 no-event + accident/disaster/crime; 53 crop-only dropped); 8,949 / 1,119 / 1,119 | reconstruction of `train_event_classifier.py` | RECOMPUTED | |
| P3 | Re-validation | relevance F1 0.9176 (n=1,046 of 1,124 scored; published 0.9166); event-type macro-F1 0.8845 (published 0.8841) | cached pipeline scores on reconstructed test | RECOMPUTED | 74–78 test rows unscored |
| P4 | Language gap | relevance F1 bn 0.934 (n=874) vs en 0.737 (n=172, 63 pos); event-type macro-F1 bn 0.893 vs en 0.807 | same | RECOMPUTED | small English n |
| P5 | Teacher event rate | Pass-1: bn 78.3% (n=8,655) vs en 27.4% (n=2,585); by source bdnews24 82.7%, bdpratidin 75.3%, thedailystar 20.7%; **no prothomalo articles** | cleaned parquet ⨝ Pass-1 | RECOMPUTED | non-random, source-ordered sample |
| P6 | Teacher provenance | Pass-1 labels: Qwen2.5-7B (Ollama) 6,884 (event rate 58.6%); **3,954 (35.2%) with no logged call** (78.6%); Qwen-14B-AWQ 203 (91.1%); Llama-3.1-8B 98 (75.5%); Qwen-7B-AWQ 97 (89.7%) | `llm_calls.jsonl` | RECOMPUTED | |
| P7 | LLM log | 26,854 calls (+1 corrupt), errors 2,369 (8.8%; vLLM 14B Pass-1 578/840 failed), 25.04 M tokens in / 4.51 M out, $0.364073, 2026-05-24 → 2026-07-09; 7,808 KG-datagen calls | same | RECOMPUTED | |
| P8 | Corpus | 685,214 cleaned (bn 98.4%); sources bdnews24 393,771 (2007–2019), prothomalo 184,454, bdpratidin 96,350, thedailystar 6,648, financialexpress 2,716; dates 2007–2025 (989 null; invalid min 1947) | cleaned parquet | RECOMPUTED | |
| P9 | Leakage (real splits) | relevance: 0 exact dup, 9 near-dup pairs; NER: 17.4% of test sentences duplicate train (WikiANN-origin 28.9%), duplicates score F1 0.953 vs 0.813 (sample); **RE: 97.1% of test pairs' sentences occur in train**; evidence: 0 doc overlap, news-domain sentence duplicates 0.9% | `audit_leakage` + exact matching | RECOMPUTED | no leakage-free claim; event-type near-dup audit not run |
| P10 | **End-to-end, real data** | Legacy reproduces **exactly** 0.772 / 0.132 / 0.032 / 0.016 (8,348 field comparisons). Corrected v2 (relaxed): type acc **0.780** [0.771–0.788]; field EM **0.320** [0.307–0.330]; relation F1 **0.282** [0.275–0.287]; location F1 **0.247** [0.240–0.252]. Exact variants lower: relation micro-F1 0.197, location F1 0.061. Event alignment: 7,012 predicted vs 9,617 silver events, matched 6,958, event recall 0.724. Per-class F1 accident 0.814 / disaster 0.756 / crime 0.863; crop 30/61 correct. Fields (F1 exact): death_count 0.234 (recall 0.166), injury 0.316 (0.226), crime_subtype 0.409, disaster_subtype 0.444, vehicles 0.301; affected_count and yield_value 0 | `ml/evaluation/e2e_v2.py` on `sample_extracted_events.jsonl` × Pass-2 parquets | RECOMPUTED, **provisional** (new evaluator, synthetic-tested before this run; relaxed matching is lenient by design) | reference is silver; predictor emits one event per article; 3 location predictions per reference |
| P11 | INT8 CPU benchmark | 4-vCPU Xeon 2.3 GHz, ORT 1.29: b=1 L=128 median 23.8–28.2 ms; L=256 54.8–66.0 ms; b=8 L=128 146–188 ms (42–55 sentences/s); peak RSS 884–891 MB; files 278.3–278.9 MB | `bench_inference.py` on Drive `model_int8.onnx` | VERIFIED (measured) | shared vCPU, 10 reps, synthetic ids, tokenisation excluded, no FP32/PyTorch comparison |
| P12 | Shipped thresholds | relevance 0.098166; event-type 0.675/0.75/0.55; the 0.81/0.78·0.51·0.74 recalibration was never published | Drive threshold files | VERIFIED_FILE | |
| P13 | NER bundle version conflict | Drive manifest `cb9d7a923e269` (2026-07-24) vs registry `c2d3e275106dc` (2026-07-20) | manifests | VERIFIED_FILE | confirm HF revision for the paper |
| P14 | Training-set sizes | NER 50,130/6,266/6,267; RE 98,978/12,372/12,373; evidence 108,721/13,619/13,469 | Drive jsonl | VERIFIED_FILE | |

**Narrative implications.** (1) The end-to-end story is no longer "0.13 is an artefact": roughly half to two-thirds of the *gap to 1.0* remains after correction; counts (death/injury) are genuinely poorly recovered (recall 0.17–0.23) and location is over-generated (≈3 predictions per reference). (2) RE and NER headline metrics are inflated by split leakage; relevance/event-type are close to clean but language-imbalanced (English clearly weaker). (3) The silver data are teacher-heterogeneous (base rate 58.6%–91.1% by teacher) with a third of labels of unlogged provenance. (4) Efficiency is now measurable: ≈ 25–28 ms per short sentence per model on 4 shared vCPUs; model size 279 MB.
**Still open:** event-type near-duplicate audit; FP32/PyTorch speed and INT8-vs-FP32 accuracy; training runtimes/hardware; `e2e_v2` review of the relaxed-matching assumptions against 100 manually checked pairs; Gold-300; `prothomalo` and post-2020 Bengali coverage of the silver data.

**Addendum (INT8 accuracy, RECOMPUTED):** the shipped INT8 graphs on the full published test splits give relevance **F1 0.9155** (P 0.8784, R 0.9559, ROC-AUC 0.9573; n=1,124) vs FP32 0.9166, and event-type **macro-F1 0.8796** (is-event F1 0.9296) vs FP32 0.8841 (n=1,119): quantisation cost −0.11 and −0.45 F1 points. NER/RE/evidence INT8 accuracy not measured. Throughput for 1,124 relevance articles incl. tokenisation: 96 s on 4 shared vCPUs. (`22` §8)
