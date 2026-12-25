# 01 — Leakage remediation report (v0.3)

Status vocabulary: **VERIFIED** (read from a primary file), **RECOMPUTED** (calculated here from real data), **HUMAN-VALIDATED** (none yet), **HISTORICAL** (reported earlier, not re-derived), **PROVISIONAL**, **MISSING**, **PLANNED**. Every number below is RECOMPUTED unless marked. Data are private (article text, LLM outputs); only ids/hashes/aggregates are in this package. `leakage_free_claim` is **false** for every dataset and version.

## 1. What was found (original splits) and what was done

| Dataset | Original issue (RECOMPUTED) | v3 policy | Result in v3 (RECOMPUTED, `04_POST_REMEDIATION_LEAKAGE_AUDIT.json`) |
|---|---|---|---|
| **NER** (50,130 / 6,266 / 6,267) | 1,093 test sentences (17.44%) token-identical to a training sentence (normalised: 1,113 = 17.76%); WikiANN's own train/valid/test partitions pooled and reshuffled (25,633 rows in the wrong partition); 1,312 duplicate groups spanning partitions | WikiANN keeps its **original partition** (from the `source` tag); a duplicate group present in several partitions is kept in the earliest (train > valid > test) and later copies **dropped** (2,233 rows); conflicting-label duplicates dropped from valid/test (17); news rows (`newsintel_silver`, `weak_dict`) group-split 80/10/10 on their own | 38,530 / 10,965 / 10,918; duplicates in train: 0; partition violations 0; cross-partition groups 0 |
| **RE** (98,978 / 12,372 / 12,373) | 12,017 test pairs (97.12%) share a sentence with training; 2,153 (17.4%) share (sentence, head, tail); 11,380 of 19,411 sentence groups spanned partitions | group = normalised sentence + near-duplicate sentences; **all pairs of a sentence in one partition**; stratified by relation and source | 98,978 / 12,374 / 12,371; shared sentences 0; shared (sentence, head, tail) 0 |
| **Evidence** (108,721 / 13,619 / 13,469) | document overlap 0, but 1,898 test rows (14.09%) have a sentence that also occurs in training (FEVER: 1,800 of 1,840 test rows) | document partitions kept; documents linked by shared sentences form a giant component (29.8% of documents, > 10% limit) → **filter policy**: valid/test rows whose sentence or near-duplicate occurs in an earlier partition are dropped (3,992 exact + 20 near-duplicate rows) | 108,721 / 11,552 / 11,524; shared sentences 0; **FEVER almost vanishes from valid/test** (37 / 28 rows) |
| **Relevance** (8,992 / 1,124 / 1,124, lineage A) | exact duplicates 0; **6 test rows (0.53%) with a near-duplicate in train**; 60 incident keys span partitions (25 test articles); 2 cross-prefix id-suffix groups spanned partitions | one **grouped article split** shared by relevance and event type: groups = exact + near-duplicate text (5-word shingles, Jaccard ≥ 0.8) + cross-prefix id suffix + same incident key; stratified by event combination and language | 8,993 / 1,123 / 1,124; near-duplicate test rows 0; incident keys spanning partitions 0; id-suffix groups spanning 0 |
| **Event type** (8,949 / 1,119 / 1,119) | 2 test rows (0.18%) near-duplicate of train; same incident overlap | same grouped split minus crop-only articles | 8,950 / 1,118 / 1,119; near-duplicate rows 0 |

Corpus-wide (685,214 cleaned articles): 33 duplicate ids; **8 id-suffix groups span source prefixes but none has identical normalised text; 165 exact-text duplicate groups, none across prefixes** — so the v0.2 observation (`kaggle__X` vs `bdaily_en__X`) is a near-duplicate / id-suffix link, not an exact-text duplicate. In the Pass-1 set 3 suffixes appear under 2 prefixes (2 of them were split across partitions).

Deterministic and reproducible: seed 13; manifests (`manifests/*_split_manifest.json`, combined in `03_SPLIT_MANIFESTS.json`) contain only row indices / article ids, source-file sha256 and sha256 of every materialised split file; `python -m ml.data_splits materialize` rebuilt all four datasets from the original files and every sha256 matched. Split statistics before/after: `02_SPLIT_STATISTICS_BEFORE_AFTER.csv`. Policies and numbers in detail: `_agent_notes/splits.md`.

## 2. Costs of the remediation (not hidden)
* **Bengali NER evaluation almost disappears:** v3 valid/test hold 273/278 Bengali sentences (262 WikiANN + 16 news in test) because 738 of 1,000 WikiANN-Bengali test sentences duplicate an earlier-partition Bengali sentence. Valid/test are ≈ 97.5% English; the 80/10/10 target is violated (61.4/17.5/17.4) by preserving WikiANN's original partitions.
* **Evidence evaluation must be news-domain only:** FEVER is essentially absent from valid/test; evidence has 3,313 conflicting `(target, sentence)` keys (639 touch valid/test).
* **RE rare relations:** HAS_PRODUCTION_AMOUNT support 3/0/0, HAS_CROP and HAS_AFFECTED_COUNT 1 test example each; 4 relation ids occur nowhere (INVOLVES_PERSON, HAS_DAMAGE_COUNT, ARRESTED_BY, ALIAS_OF); 5 of 19 relations still have no test support. 191 conflicting RE keys (40 touch eval).
* **Residual risks (documented, not resolved):** no document ids for RE/NER (same-document leakage unmeasurable; head/tail pair overlap still 28.7%, was 42.4%); NER provenance check `derived_from_test` NOT_RUN (the weak dictionary is a static constant by code inspection only); incident linking is a heuristic that skips 1,783 events with unresolved location and 48 without a date; no temporal or source hold-out; silver labels come from teachers that were not split-aware; **cross-task contamination: 564 v3 evidence-test documents are relevance-train articles**, so end-to-end evaluation on the joint pipeline remains contaminated unless a joint split is built (owner decision).

## 3. Retraining (A3) — what was and was not done

* **XLM-R retraining of NER and RE: PENDING.** This container has no GPU. Prepared instead: `ml/training/retrain_v3.py` (frozen config + hash before training; new output directory only; validation-only checkpoint selection; one locked test evaluation guarded by `TEST_LOCK`; labels-only predictions; GPU/runtime/memory/version log), `ml/evaluation/analyze_retrain_v3.py` (breakdowns + grouped-bootstrap CIs), and the Colab notebook `notebooks/retrain_v3_ner_re_colab.ipynb`. The script was exercised end to end on CPU with a **randomly initialised miniature model** (200/300-row subsets and synthetic fixtures: SMOKE_ONLY) — this proves the code path and the guards, and produces no result. Frozen configs: `05_RETRAINING_CONFIGS.json`; status table: `06_RETRAINING_RESULTS.csv`.
* **Relevance / event type / evidence: not retrained.** Rule: retrain if > 1% of test rows are affected or the revised split cannot be evaluated independently with the existing checkpoint. The existing checkpoints can be evaluated independently on the **original test sets with leaked rows removed** (no rearrangement; those rows were never "trained on" in a different partition), so this was done instead (RECOMPUTED): see §4.
* **Why old checkpoints were not scored on v3 test partitions:** ~80% of v3 test rows were in the old training data, so that would not measure generalisation.

## 4. Before/after evidence (see `07_COMPONENT_METRICS_BEFORE_AFTER.csv`)

**(a) Existing XLM-R checkpoints on leakage-filtered original tests**
| Model | Historical | Leak-filtered (RECOMPUTED) | Reading |
|---|---|---|---|
| Relevance F1 | 0.9166 (n=1,124) | removing the 6–7 near-duplicate rows can change F1 by at most 0.004; 25 incident-overlap rows by at most 0.015 (worst/best-case bounds [0.9139, 0.9314]) | leak is immaterial for the headline |
| Event type macro-F1 | 0.8841 | 2 near-duplicate rows (0.18%): immaterial | — |
| Evidence pooled F1 | 0.6865 | **0.6601** after removing 1,898 leaked rows (grouped-bootstrap CI [0.627, 0.769]); leaked rows alone score F1 0.898 | pooled number was inflated by FEVER overlap |
| Evidence news-domain F1 | 0.5961 | **0.5974** (n = 7,479) | news-domain result is unaffected |
| NER entity-F1 | 0.8407 | on the 1,000-sentence prediction sample: duplicates 0.953 (n=167) vs non-duplicates 0.813 (n=833) | the headline is flattered by duplicates; full-test effect needs the full prediction file |

**(b) CPU proxy experiments** (`ml/evaluation/proxy_leakage.py`; identical cheap model trained on the original and on the v3 split; **not XLM-R**, absolute values meaningless)
| Task | Original → v3 | CI (v3) | Notes |
|---|---|---|---|
| NER entity-F1 | 0.602 [0.590, 0.614] → **0.508** [0.498, 0.517] | grouped bootstrap by normalised sentence, 1,000 draws | on the original test duplicates score 0.902 vs unseen 0.558; news-domain (`newsintel_silver`) 0.642 → 0.608; Bengali 0.818 → 0.552 (n 1,248 → 278). The test **composition changed** (v3 ≈ 90% WikiANN-test), so the overall drop cannot be attributed to leakage removal alone |
| RE macro-F1 (supported classes) | 0.872 [0.844, 0.886] → **0.806** [0.777, 0.884] | grouped by sentence | accuracy 0.882 → 0.872; intervals overlap widely; unique test sentences 7,733 → 1,957 (pairs per sentence increased): composition changed; a bag-of-words proxy is only weakly sensitive to shared sentences (on the original test, rows with unseen sentences scored no worse than seen ones) |

**(c) Cheap baselines on both partitions** (`14_BASELINE_COMPARISON.csv`; RECOMPUTED, CPU): relevance TF-IDF+LR F1 0.907 → 0.911; keyword rule 0.821 → 0.813; event-type macro-F1 TF-IDF+LR 0.849 → 0.830, rule 0.748 → 0.735 — i.e. grouped re-splitting of articles changes cheap-baseline scores by ≤ 0.02, consistent with the small measured article-level overlap.

**Interpretation limits.** No before/after comparison here isolates leakage removal: v3 also changes test composition, class balance and sizes. No XLM-R model has been retrained on v3; do not write that "leakage removal reduced NER/RE performance by X" for the published architecture.

## 5. Recommended actions
1. Run the Colab notebook for NER and RE (GPU) and report v3 results beside the historical ones with the caveats above.
2. Decide on a joint article-level split across relevance, event type and evidence, and on a temporal/source hold-out.
3. Build a Bengali news NER gold set (v3 leaves 16 Bengali news test sentences).
4. Treat the v3 splits as the primary evaluation for any new training; keep the original splits only for reproducing historical numbers.
