# 22 — Second Drive intake: the `newsintel-ai` root folder

**Input.** The author shared the Drive root (`newsintel-ai`, public link): 1,312 entries / 176 folders (`artifacts`, `backend`, `data`, `models`, `newsintel_*`, `notebooks`, `reports`, `scripts`, `tests` + `README.md`, `requirements.txt`, `smoke.py`). Downloaded (scratch directory **outside** the repo and the package, because they contain article text and LLM outputs): all model `config.json` / threshold / manifest / README files, the five `model_int8.onnx` bundles (279 MB each), `data/generic/processed/*` (NER/RE/evidence splits, scores), `data/distill/task1–4_*.parquet`, `data/llm_calls/llm_calls.jsonl` and logs, `data/staging` reports + Pass-1/Pass-2/verified/located parquets + the 1.25 GB `02_cleaned_articles.parquet`, `artifacts/generic/*.jsonl`. **Not downloaded:** weights (`*.safetensors`, `model.onnx` FP32), the 1.4 GB canonical parquet, embedding caches, public-dataset arrows. Only aggregate tables are in `drive_results/` (re-generate with the `_build/analyze_*.py` scripts, run with `python -I`).

Status vocabulary as in `20`: VERIFIED-FILE (read from a Drive file), RECOMPUTED (recalculated from raw data/predictions/confusion counts).

## 1. Provenance questions now answered

| Question | Answer (evidence) |
|---|---|
| **Which lineage produced the published bundles?** | **Lineage A (`ml/training` logic).** `03_pass1_results.parquet` has **11,240** rows; a stratified 80/10/10 split with seed 13 (`train_event_detector.py:163-165`) gives **8,992 / 1,124 / 1,124** and a test set of **748 positives / 376 negatives — identical to the published confusion matrix** (TP 720, FP 103, FN 28, TN 273). Checkpoint steps (562 × batch 16 = 8,992) match. Event-type: reconstructing `train_event_classifier.py` gives 11,187 kept rows (53 crop-only dropped), **8,949 / 1,119 / 1,119** (560 steps × 16 ≥ 8,949 ✓). The repo defaults differ from the run configs (3 ep/bs 16/lr 2e-5), but the data/split logic is the repo's. The Aug-11 INT8 rescoring (lineage B, `random_state=0`, 20,188 / 6,532 / 92,296-row sets) is **not** the evaluation of these bundles. |
| Which thresholds ship? | The Drive bundles carry **relevance 0.098166 (recall floor 0.97)** and **event-type 0.675 / 0.75 / 0.55** (threshold files + manifests). The 0.81 / 0.78·0.51·0.74 recalibration of 2026-08-11 lives only in the author's local `models/` folder and was never published to this Drive. |
| Evidence "target-conditioned"? | The published manifest declares `text-pair`, `train_evidence_selector.py` builds (target, sentence) pairs, and the Drive test-prediction file carries `target` + `sentence` columns — all consistent with pair input (INFERRED; the scoring code itself is not on Drive). The single-sentence input found in the Aug-11 commit belongs to the *lineage-B* checkpoint. The earlier claim that the **published** model is single-sentence is withdrawn; a conditioned-vs-unconditioned ablation is still needed before claiming benefit from conditioning. |
| 26,857 calls vs 13,150 | **Reproduced**: `llm_calls.jsonl` has 26,854 parseable lines (+1 corrupt) = 26,855 cached entries; `12_evaluation_metrics.json` reports 26,857 calls, **2,369 with errors (8.8%)**, 25.04 M tokens in / 4.51 M out, $0.364073. The 13,150 in the dashboard excluded 7,808 knowledge-graph data-generation calls (`kg_ner_datagen` 4,995; `kg_re_datagen` 2,813) and cached/zero-latency rows. |
| "≈758,000" | No match anywhere. The only "758" in the Drive/repo is `recover_pass1.progress`: **758 / 758 rows** (the recovered Pass-1 labels). A thousand-fold slip (758 → 758,000) is a **plausible but unverified** explanation; otherwise unexplained. |
| NER bundle version | Drive `model_manifest.json` for NER says version **`cb9d7a923e269`, created 2026-07-24**, while the registry/KG notebook say `c2d3e275106dc` (2026-07-20); the other four manifests match the registry (2026-07-20). NER was republished after the registry was written (README says all five on 07-20). The ONNX manifests now embed metrics (the "metrics: {}" statement in `evaluation-status.md` is outdated for the Drive copies). |
| Training-set sizes | NER **50,130 / 6,266 / 6,267** sentences (steps 3,134 × 16 ✓); RE **98,978 / 12,372 / 12,373** pairs (steps 6,187 × 16 ✓); evidence **108,721 / 13,619 / 13,469** rows, 0 document overlap; relevance **8,992 / 1,124 / 1,124**; event type **8,949 / 1,119 / 1,119**. |

## 2. Corpus facts (RECOMPUTED from `02_cleaned_articles.parquet`, 685,214 rows; `corpus_*.csv`)

| Source | Language | Cleaned articles | Date span | Prefilter keep rate | Pass-1 articles | Teacher event rate |
|---|---|---:|---|---:|---:|---:|
| bdnews24 | bn | 393,771 | 2007-06 → 2019-10 | 7.4% | 3,495 | **82.7%** |
| bdpratidin | bn | 96,350 | 2017-12 → 2020-09 | 5.4% | **5,160 (= all 5,160 kept)** | 75.3% |
| prothomalo | bn | 184,454 | 2016-01 → 2025-08 | 5.5% | **0** | — |
| thedailystar | en | 6,648 | 1947* → 2025-05 | 14.2% | 1,673 | **20.7%** |
| thefinancialexpress | en | 2,716 | 2017-10 → 2025-05 | 22.2% | 608 | 37.3% |
| unknown / newagebd | en | 1,160 / 115 | 2017–2022 / – | 24.5% / 15.7% | 286 / 18 | 45.1% / 38.9% |

(*impossible earliest date: 1947-08-23; 989 articles have no `published_at`; 33 duplicate `article_id`s; date range of the whole corpus 2007 → 2025.) Totals: bn 674,574 (98.4%), en 10,607. Prefilter keeps 6.6% of Bengali but 17.4% of English articles.

**Consequences (important for the paper):**
1. **The silver set is a non-random, source-ordered sample**: it contains an article count equal to *every* `bdpratidin` prefilter survivor (5,160 = 5,160; INFERRED to be all of them) but only 12% of the `bdnews24` survivors and **none from `prothomalo`**, the largest source after 2019. Pass-1 articles by year: 2007–09 3,495; 2015–20 ≈ 5,500; 2021–25 ≈ 2,100 (almost entirely English). Source, language and era are almost perfectly confounded.
2. **Teacher event rate is 78.3% for Bengali vs 27.4% for English** (Pass-1, n = 8,655 / 2,585). A classifier can partly learn "language/outlet → event", and per-language metrics are not comparable (different priors).
3. Pass-1 label provenance (`teacher_pass1_label_provenance.csv`, VERIFIED from logs): Qwen2.5-7B (Ollama) 6,884 articles (event rate 58.6%); **3,954 articles (35.2%) have no logged successful call** (pre-log or recovered labels; event rate 78.6%); Qwen2.5-14B-AWQ (vLLM) 203 (91.1%); Llama-3.1-8B (OpenRouter) 98 (75.5%); Qwen2.5-7B-AWQ 97 (89.7%); 29 articles were labelled by >1 model. **The teachers disagree sharply on the base rate (58.6% vs 91.1%)**, so label noise is teacher-dependent and 35% of labels have unknown provenance.
4. Teacher reliability from logs: vLLM Qwen-14B had 578/840 failed Pass-1 calls (69%) and 776/1,996 failed Pass-2 accident calls (39%), almost all connection errors (1,906 vLLM connection failures in total); Ollama Qwen-7B Pass-1 failed 17/8,301. Confidence saturates for the Qwen models (≥ 0.95 for 99.0% / 97.4% of events, never < 0.7) but not for Llama-3.1-8B (mean 0.78, 9.1% < 0.7), the only model for which the 0.7 fallback could fire.

## 3. Re-validation of the published relevance and event-type results (RECOMPUTED)

Cached pipeline scores (`relevance_scores.parquet`, `event_type_scores.parquet`, 46,110 prefilter survivors) joined to the **reconstructed** lineage-A test splits (74–78 test articles have no cached score because they were never prefilter survivors):

| | Published | Recomputed (cached scores, reconstructed test) | n |
|---|---|---|---|
| Relevance P / R / F1 @ 0.098 | 0.8748 / 0.9626 / 0.9166 | 0.8767 / 0.9625 / **0.9176** | 1,046 of 1,124 |
| Event-type macro-F1 (thresholds 0.675/0.75/0.55) | 0.8841 | **0.8845** | 1,046 of 1,119 |
| Event-type is-event P / R / F1 | 0.9014 / 0.9596 / 0.9296 | 0.9025 / 0.9596 / **0.9302** | 1,046 |

Both published headline numbers are therefore **independently reproduced**, and the lineage assignment is confirmed. The tables also expose what the headline hides (test split, silver labels):

| Slice (test) | n | pos | relevance F1 | R | specificity | event-type macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Bengali | 874 / 851 | 683 | **0.934** | 0.980 | 0.581 | 0.893 |
| English | 172 / 195 | 63 | **0.737** | 0.778 | 0.807 | **0.807** (is-event F1 0.840, R 0.808) |
| bdnews24 | 352 / 342 | 289 | 0.950 | 0.993 | 0.556 | 0.906 |
| bdpratidin | 522 / 509 | 394 | 0.923 | 0.970 | 0.594 | 0.880 |
| thedailystar | 91 / 94 | 34 | 0.667 | 0.647 | 0.825 | 0.786 |

* The gate flags **85.7% of Bengali** test articles (specificity 0.58): on Bengali it is a recall-first filter that rejects few non-events; on English it is weaker on both precision (0.70) and recall (0.78). Language-level CIs are wide (English n = 172, 63 positives).
* Validation split (n≈1,049): F1 0.929; training in-sample: F1 0.951.
* **Caveat:** these scores are the pipeline's cached model outputs (assumed from the published INT8/FP32 model; same threshold) — not a fresh inference run.

## 4. Leakage audit on the real splits (RECOMPUTED; `leak_*.json`, `drive_results/*.json`)

| Task | Check | Result | Verdict |
|---|---|---|---|
| Relevance (lineage A, 11,240 rows, tool `audit_leakage --scheme training_lineage`) | exact duplicate text across splits | 0 | PASS |
| | article-id overlap | 0 | PASS |
| | near-duplicates (5-word shingles, Jaccard ≥ 0.8) | **9 cross-split pairs** | FAIL (small: 9 pairs / 11,240 docs) |
| | duplicate text with conflicting labels | 0 | PASS |
| | prompt-example overlap | 0 (138 snippets × 2,248 eval rows) | PASS |
| | threshold selection | on the validation split (`train_event_detector.py:254-275`) → clean for lineage A; the tool's "threshold tuned on reported rows" flag applies only to the Aug-11 rescoring scheme | N/A for lineage A |
| | source / incident overlap | not meaningful for a random row split (all sources appear in all splits by construction; incident ids not available) | NOT_RUN |
| NER (50,130 / 6,266 / 6,267) | test sentences identical (token-sequence) to a training sentence | **1,093 / 6,267 = 17.4%** (validation 17.0%); WikiANN-train-origin test rows **864 / 2,991 = 28.9%**; newsintel_silver 10 / 809 (1.2%); weak_dict 7 / 250 | **FAIL** |
| | WikiANN original splits | pooled and reshuffled: training set contains 8,773 `wikiann_test` rows, test contains 2,991 `wikiann_train` rows | structural leak (confirmed) |
| | effect on score (1,000-row sample) | duplicate sentences F1 **0.953** (n=167) vs non-duplicates **0.813** (n=833); WikiANN duplicates 0.971 vs 0.811 | de-duplicating lowers the sample F1 0.831 → 0.813 (−1.8 pt) |
| RE (98,978 / 12,372 / 12,373) | test pair whose **sentence** occurs in training | **12,017 / 12,373 = 97.1%** (valid 97.2%); identical (sentence, head, tail) in training: 2,150 (17.4%) | **FAIL (severe)**: row-level split of pair rows; 7,733 unique test sentences vs 19,279 train |
| Evidence (108,721 / 13,619 / 13,469) | document-id overlap | 0 | PASS (document-level split) |
| | exact sentence overlap test∈train | 1,884 / 13,469 = 14.0% overall; **news-domain 69 / 7,555 = 0.9%** | public-source reuse (FEVER/HotpotQA/Re-DocRED), news clean |

**Conclusions.** (i) Relevance and evidence (news slice) are the cleanest results; relevance has 9 near-duplicate pairs only. (ii) **NER is moderately and RE severely leaky** under the current splits; the RE macro-F1 0.782 / accuracy 0.939 cannot be reported as generalisation to unseen sentences without a sentence-level re-split. (iii) Event-type split is row-level (articles are unique ids; near-duplicates not audited because of time — run `audit_leakage --task event_type` with the reconstructed split). No leakage-free claim.

## 5. Real CPU benchmark of the INT8 bundles (VERIFIED, measured here; `bench_int8_container_cpu.csv`)

Hardware: **Intel Xeon @ 2.30 GHz, 4 vCPU, 15 GiB RAM, no GPU**, Python 3.13, ONNX Runtime 1.29.0 (CPUExecutionProvider, all threads). Inputs are synthetic token ids of exact length (no padding, **tokenisation excluded**); 3 warm-up + 10 timed runs per config; one process per model. File size 278.3–278.9 MB each; peak RSS 884–891 MB.

| Model | b=1, L=128 median / p95 ms | b=1, L=256 | b=8, L=128 | b=8, L=256 | sentences/s (b=8, L=128) |
|---|---|---|---|---|---:|
| relevance | 25.9 / 26.3 | 60.7 / 61.5 | 166.5 | 528.8 | 48.1 |
| event_type | 24.9 / 25.1 | 59.5 / 62.0 | 152.3 | 464.5 | 52.5 |
| evidence | 23.8 / 24.2 | 54.8 / 57.8 | 149.4 | 603.6 | 53.5 |
| ner | 28.2 / 28.6 | 66.0 / 81.8 | 188.5 | 586.3 | 42.4 |
| re | 25.1 / 26.3 | 57.5 / 76.9 | 146.4 | 558.9 | 54.6 |

Reading: a single 128-token sentence costs ≈ 24–28 ms per model on 4 shared vCPUs; cost grows ≈ linearly in tokens (≈ 4,300–7,000 tokens/s). Summing the five single-call medians at L=256 gives ≈ 0.3 s, but this is a lower bound: evidence, NER and RE run once per sentence or entity pair, so per-article cost is higher (the L4 GPU pipeline sustained 14.5 articles/s). **Limits:** shared cloud vCPU (not a controlled benchmark); n = 10 reps; synthetic inputs; no FP32/PyTorch comparison (weights not downloaded; the Drive's `pytorch_cpu_ms = 166.2` has no recorded configuration and cannot be compared); INT8-vs-FP32 accuracy remains unmeasured.

Student pipeline on GPU (`pipeline_funnel.json`, from `20`): 14.5 articles/s for the two computed stages on an L4.

## 6. Other verified facts
* `12_evaluation_metrics.json` (VERIFIED-FILE): numbers located in body **207 / 10,396 = 1.99%** (`not_located` 10,189); numeric slots by field: death 3,343, victim 2,121, suspect 1,804, arrested 1,413, injury 1,206, damage text 221 …; `events_with_unresolved_location` 1,783; incident member histogram {1: 7,884; 2: 379; 3: 66; 4: 18; 5: 2; 6: 1; 7: 1}.
* Prefilter (`02b_prefilter_report.json`): kept by keyword 45,081; by embedding 1,383; keyword-only 44,727; embedding-only 1,029; per-type keyword hits crime 21,397 / disaster 11,490 / accident 10,574 / crop 2,133.
* Timeline: LLM calls logged 2026-05-24 → 2026-07-09; models published 2026-07-20 (NER 07-24).
* `data/distill/xlmr/{ner,relation}` (13-entity / 16-relation lineage) are the **superseded** models; `kg_ner_datagen`/`kg_re_datagen` LLM calls fed that lineage (INFERRED from names/dates).

## 7. What changes in the manuscript claims
* **Reportable (now well supported):** relevance F1 0.917 and event-type macro-F1 0.884 as *silver-agreement* results on lineage-A test sets (n = 1,124 / 1,119), **independently reproduced**, with the language/source breakdown above; evidence news-domain F1 0.596 (82.6% Bengali) and public-source R@1; INT8 CPU latency/size/memory (with hardware stated).
* **Reportable only with caveats:** NER 0.841 (17% duplicate test sentences, 82% WikiANN; news-domain ≈ 0.79); RE 0.782 (97% of test sentences also in training — recompute after re-split before using).
* **Must be disclosed:** silver labels come from ≥ 5 teacher configurations with 35% unlogged provenance and teacher-dependent base rates; the labelled sample excludes Prothom Alo and mixes source/language/era; teacher event rate differs 78% (bn) vs 27% (en).
* **Still open:** e2e `e2e_v2` on the full prediction/silver pairs (`artifacts/generic/*.jsonl` are available on Drive: run it); FP32/PyTorch comparison; training runtimes; Gold-300.

## 8. INT8-vs-FP32 accuracy for relevance and event-type (RECOMPUTED by running the shipped graphs; `drive_results/int8_accuracy_published_test_splits.json`)
The shipped `model_int8.onnx` files were run (ONNX Runtime 1.29 CPU, tokenizers 0.22.2, `title + "\n" + body`, max_length 256, batch 16) on the **full** reconstructed lineage-A test splits (no unscored rows):

| Model | n | INT8 result | Published (FP32 training-time) | Difference |
|---|---:|---|---|---|
| Relevance @0.098 | 1,124 | P 0.8784, R 0.9559, **F1 0.9155**, ROC-AUC 0.9573, specificity 0.737 (TP 715, FP 99, FN 33, TN 277) | P 0.8748, R 0.9626, F1 0.9166, ROC-AUC 0.9571 | F1 −0.11 pt; ROC-AUC +0.02 pt |
| Event-type @0.675/0.75/0.55 | 1,119 | macro-F1 **0.8796** (accident 0.900, disaster 0.817, crime 0.922); is-event P/R/F1 0.9098 / 0.9502 / **0.9296** | macro-F1 0.8841; is-event F1 0.9296 | macro-F1 −0.45 pt; is-event identical |

INT8 outputs agree with the cached pipeline scores on 98.4% of relevance decisions (corr 0.990, mean |Δp| 0.016). Conclusion: dynamic INT8 quantisation costs ≤ 0.5 F1 points on these two models. Not measured: NER, RE, evidence (no INT8 predictions on their test sets), and FP32 latency. Runtime for 1,124 articles: 96 s (≈ 85 ms/article at padded length ≤ 256, 4 shared vCPUs, batch 16, including tokenisation).

**Note on the 9 relevance near-duplicate pairs:** 2 of the 9 listed example pairs are the *same article ingested under two source prefixes* (`kaggle__<hash>` and `bdaily_en__<hash>` share the identical hash suffix), i.e. exact `body_hash` de-duplication in notebook 02 did not merge copies from different Kaggle datasets. This is a corpus-level duplicate problem, not only a split problem (CONFIRMED on the examples; corpus-wide prevalence not measured).
