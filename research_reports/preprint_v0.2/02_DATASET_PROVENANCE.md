# 02 — Dataset provenance and reconciliation

Companion table: `03_DATASET_STATISTICS.csv` (one row per dataset, with status and verification basis). Tags: VERIFIED / HISTORICAL UNVERIFIED / INFERRED / MISSING / PLANNED. All counts below come from executed-notebook cell outputs committed in the repo (`notebooks/staging/*`, `notebooks/colab/*`) or committed docs; the parquets themselves are not in this checkout, so nothing was recounted.

## 1. Reconciling the numbers in manuscript v0.1

| v0.1 number | Verdict | What it actually is |
|---|---|---|
| **≈758,000 collected articles** | **MISSING** | The string occurs nowhere in the repo, notebooks, docs or git history. Cannot be reconciled. Hypothesis only (UNVERIFIED): a pre-merge raw row count summed over all Kaggle sources (the merged canonical set is 713,239). Do not cite; recount from `data/kaggle/*` on the Drive. |
| **713,239 canonical** | VERIFIED | Output of notebooks 01/01b/01c (multi-source merge): `en 10,845 + bn 702,394` (98.5% Bengali). An *earlier* single-source run (resultpf only) produced 13,674 rows — a different **data version**, not a pipeline stage. |
| **685,214 cleaned** | VERIFIED | `713,239 − 27,639 (body < 50 words) − 386 (duplicate body hash) − 0 (empty)`. Exact-hash dedup only. |
| **46,107 prefiltered** | VERIFIED but ambiguous | 46,107 = **unique `article_id`** in `02b_prefilter_results.parquet` as loaded by `02c` and `colab_build_classifiers`; the 02b notebook reports **46,110 rows kept**, and notebooks 03/07c load 46,110. The 3-row gap is **confirmed** by Drive `pipeline_funnel.json` ("deduped 3 dup article_id(s)"). Use 46,110 rows / 46,107 unique articles. |
| **38,120 downstream output records** | **RESOLVED (Drive `pipeline_funnel.json`)** | Output of Stage 4 (event-type) of the *student* pipeline run: 46,107 prefiltered → 39,346 pass the relevance gate (85.3%) → 38,120 receive an event type. A student-model count, not a silver-label count. |
| **6,583 Stage-04 retained** | **Mis-attributed** | 6,583 is the **positive count of the relevance training set** built from an earlier Pass-1 snapshot (derived: 16,088 rows = 6,583 + 9,505; 6,000 random negatives ⇒ Pass-1 snapshot of 10,088 rows). Stage-04 in the **final** run retained **7,210** of 10,938 (an intermediate snapshot had 6,584 of 10,188). |
| **≈10,000 silver records** | VERIFIED as a family | Pass-1 snapshots grew over time: 10,088 → 10,188 (10,204 labelled in 02c) → **10,938** (final). Anything written "≈10,000" must say which snapshot. Pass-1 covers 23.7% of the 46,110 survivors. |

**Answer to "different dates, versions, stages or runs?"** All four: (i) *data versions* (13,674 single-source vs 713,239 merged); (ii) *stages* (713,239 → 685,214 → 46,110 → 10,938 → 7,210 → 9,197 events → 8,935 verified → 8,351 incidents); (iii) *runs/snapshots of the same stage* (Pass-1: 10,088 / 10,188 / 10,938); (iv) numbers with no recoverable origin (758k, 38,120).

## 2. The funnel (final staging run) — VERIFIED

```
713,239  canonical (en 10,845 | bn 702,394)
685,214  cleaned          (-27,639 short, -386 dup)
 46,110  prefiltered      (-93.3%; recall vs teacher labels 89.4%, specificity 63.9%)
 10,938  Pass-1 classified (23.7% of survivors; no_event 3,728 = 34.08%)
  7,210  target-event articles (accident 2,329 / disaster 1,321 / crop_report 57 / crime 3,530)
  9,197  Pass-2 events (accident 3,403 / disaster 1,386 / crop 61 / crime 4,347)
  8,935  verified (span-resolution 97.15%)
  8,351  incidents (3,095 / 1,201 / 60 / 3,995; 467 multi-member)
 18,180  evidence rows | 5,266 entity rows | 10,175 numeric-history rows | 6 publishers
```

The Pass-1 sample (10,938) is **not a random sample** of the prefilter output: it is whatever the resumable driver had completed across several provider switches (Ollama → vLLM → OpenRouter). Language, source and date mix of the classified subset are MISSING; since the canonical corpus is 98.5% Bengali but most example rows shown in notebooks are English Daily Star stories, the **language composition of the silver set is a first-order unknown** and must be tabulated before any per-language claim.

## 3. Per-dataset facts

For every dataset: name/source, version/date range, languages, original and processed counts, class distribution, splits, dedup, missing-value handling, licence, hash. Where the field is blank the evidence is MISSING.

### 3.1 News corpus (Kaggle)
* Sources (01b, VERIFIED): `sanjidh090/resultpf` (en), `towhidultonmoy/english-newsarticles-of-bangladeshdaily-updated` (en), `saifkhancse/prothomalo-dataset` (bn), `shakirulhasan/bangla-news-datasets-from-bdpratidin` (bn), `peyash/bdnews24-corpus` (en); plus `ebiswas/bangla-largest-newspaper-dataset` (bn; 21 JSON files, 22.8 GB; sub-sources `pro-`, `jug-`, `itte-`) explored in 01d. Per-source row counts and which sources reached the canonical set: MISSING (`01_canonical_articles.parquet` source column).
* Date range: resultpf sample rows show 2024-07; full coverage MISSING (`published_at`/`collected_at` are in the schema; ranges not printed).
* Dedup: exact `body_hash` only (386 removed). **Near-duplicates and syndicated copies are not removed.** Within-source duplicate `article_id`s were 20.1% in the early resultpf run (2,752/13,674; "handled by notebook 02").
* Missing values: publisher null in 1,572/13,674 early rows; a few Kaggle files are empty (`dailysun_daily_news.csv`, `dhakatribune_daily_news.csv`: 61 bytes); `thedailystar` had all-null `publish_date` in an old dataset version (01c comment). Policy for null dates/sources downstream: MISSING (not documented).
* **Licence / redistribution: UNVERIFIED and likely restrictive.** The articles are third-party copyrighted news scraped by Kaggle uploaders; the repo publishes no corpus (`data/` is gitignored; README: dataset not published; `docs/datasets/data-governance.md`). Dataset-level licence strings from each Kaggle page were not recorded. **Do not redistribute article text; release IDs/hashes only.**
* Hash/manifest: none recorded (MISSING). `ml/evaluation/audit_leakage.py` and Gold-300 `sample` both emit sha256 manifests for new runs.

### 3.2 Silver label sets
See `04_SILVER_LABELING_PROTOCOL.md` §6 for construction and `03_DATASET_STATISTICS.csv` rows D05–D15 for counts and splits. Split definitions as read from code:

| Task | Split method (VERIFIED in code/notebook) | Group-aware? |
|---|---|---|
| Relevance, lineage A | stratified 80/10/10, seed 13 (`train_event_detector.py:163-165`) | no (row = article) |
| Event-type, lineage A | 80/10/10 stratified on label-combination bucket, seed 13 (`train_event_classifier.py:179-182`) | no (row = article) |
| Relevance / event-type, lineage B | `train_test_split(0.2, random_state=0)` (stratified for relevance) | no |
| Evidence, lineage A | **document-level** 80/10/10 shuffle (`prepare_evidence_dataset.py`) | yes (by doc) |
| Evidence, lineage B | `GroupShuffleSplit(0.2, rs=0, groups=article_id)` | yes |
| NER | **row-level** shuffle then 80/10/10 over public+silver+weak sentences (`prepare_ner_dataset.py:416-430`) | **no** |
| RE | **row-level** shuffle then 80/10/10 over entity-pair rows (`prepare_re_dataset.py:341-345`) | **no** |

### 3.3 Auxiliary public datasets (downloaded vs used)

`ml/preprocessing/download_public_datasets.py` writes `01_dataset_download_report.csv`; **now supplied from Drive**: WikiANN bn 12,000 / en 40,000; MultiCoNER bn 30,077 / en 267,632 (first attempt unavailable, retry ok); Re-DocRED 4,053; SemEval-2010 T8 10,717; DocRED unavailable. *Used* counts remain unknown except through the test files (see `20`): and *used* counts are bounded only by the configured caps:

| Dataset | Used for | Configured cap (VERIFIED in code) | Realised rows | Licence (to confirm on each card) |
|---|---|---|---|---|
| WikiANN (`unimelb-nlp/wikiann`, bn + en) | NER (PER/ORG/LOC) | none visible; ingests all HF splits | MISSING | CC-BY-SA / ODbL-style per dataset card — CONFIRM |
| MultiCoNER v2 (BN, EN) | NER | CoNLL files via `hf_hub_download`; code notes it may be skipped | MISSING (may be 0) | CC-BY 4.0 per MultiCoNER card — CONFIRM |
| DocRED / Re-DocRED (`tonytan48/Re-DocRED`) | RE, evidence | evidence: ≤1,000 docs, ≤5 rels/doc | MISSING | MIT-style / research — CONFIRM |
| SemEval-2010 Task 8 | RE fallback | used only if DocRED unavailable | MISSING | research licence — CONFIRM |
| FEVER (`copenlu/fever_gold_evidence` or `fever v1.0`) | evidence | ≤4,000 claims | MISSING | CC-BY-SA 3.0 / Wikipedia terms — CONFIRM |
| HotpotQA | evidence | ≤1,500 questions | MISSING | CC-BY-SA 4.0 — CONFIRM |
| TACRED | **not used** (LDC licence) | — | 0 | licensed |

Licence strings in the last column are the *expected* terms from general knowledge and were **not** read from dataset cards offline; they are tagged CONFIRM. The README states the five models are CC-BY-NC-4.0 (`LICENSE-MODELS`), which is consistent with training on CC-BY-SA/NC-encumbered sources but the licence-compatibility analysis has not been written (MISSING).

Evidence-selector domain shift (HISTORICAL UNVERIFIED, evaluation-status.md): public rows score 0.96–0.98 recall@1 vs 0.81 for the in-domain slice; blended 0.89 is therefore not a domain estimate. The share of public-benchmark rows inside the blended evaluation set is MISSING (only the domain slice, n=7,555, is documented).

## 4. What must be recomputed on the Drive before submission
1. `Counter` of `source` × `language` × month for canonical, cleaned, prefiltered, Pass-1 and Pass-2 sets (resolves the language-composition unknown and the 758k/38,120 questions).
2. `01_dataset_download_report.csv` and per-split row counts for the three auxiliary-data builds.
3. sha256 of every parquet/model/threshold file → `18_ARTIFACT_MANIFEST.json` (script provided in `15_REPRODUCIBILITY_GUIDE.md`).

## 5. Update after the Drive `reports/generic` intake
Evidence test composition (13,469 rows): newsintel 7,555 · Re-DocRED 2,713 · FEVER 1,840 · HotpotQA 1,361 (bn 6,239 / en 7,230; positives 26.6%). NER test sample (1,000 sentences): WikiANN 821 (train/validation/test pooled), newsintel_silver 132, weak_dict 47, MultiCoNER 0 (INFERRED unused). Relevance published test set n=1,124 (Pass-1 rows only). RE test: 12,373 pairs over 14 of 19 relations. Details and tables: `20_DRIVE_INTAKE_RECONCILIATION.md`, `03_DATASET_STATISTICS.csv` rows D29–D31.

## 6. Update after the root-folder intake
* Corpus (Drive `02_cleaned_articles.parquet`): 685,214 rows, 685,181 unique ids; bn 674,574 (98.4%) / en 10,607; sources bdnews24 393,771 (2007–2019), prothomalo 184,454 (2016–2025), bdpratidin 96,350 (2017–2020), thedailystar 6,648, thefinancialexpress 2,716, unknown 1,160, newagebd 115; `published_at` null 989; invalid min 1947-08-23; range 2007–2025.
* **≈758,000** still unexplained; the only "758" found is `recover_pass1.progress` = 758/758 rows (plausible thousand-fold slip, unverified). **38,120** and **46,107** resolved in `20`.
* Pass-1 snapshots: the Drive `03_pass1_results.parquet` has **11,240** rows (the notebook outputs of 10,088/10,188/10,938 are earlier snapshots); event rate 66.6%.
* Auxiliary datasets (downloaded counts in `20`): in the published NER test, WikiANN contributes 5,208 of 6,267 sentences (83.1%), MultiCoNER 0; RE test = docred 4,525 + negative 7,148 + newsintel_silver 700; evidence test = newsintel 7,555 / Re-DocRED 2,713 / FEVER 1,840 / HotpotQA 1,361.
