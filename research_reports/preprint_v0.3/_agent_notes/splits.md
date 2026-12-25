# v3 split remediation — policies, decisions, numbers (agent notes)

All numbers RECOMPUTED by `python -m ml.data_splits build` + `python -m ml.evaluation.audit_leakage_v3`
on the private intake copy (seed 13). Artifacts: `../manifests/*_split_manifest.json`, `../03_SPLIT_MANIFESTS.json`,
`../04_POST_REMEDIATION_LEAKAGE_AUDIT.json`, `../02_SPLIT_STATISTICS_BEFORE_AFTER.csv`. No text in any of them.
`leakage_free_claim` is **false** for every dataset/version (provenance checks `derived_from_test` = NOT_RUN; RE/NER have no ids).

## Policies
* **Grouping** (`ml/data_splits/grouping.py`): normalisation = `audit_leakage.normalize_text`; exact groups + near-dup groups
  (word-shingle Jaccard >= 0.8; k=5 articles/RE/evidence, k=3 NER token sequences; rarest-first prefix filter, `max_block` 2000,
  0 blocks skipped in every real run) + extra link keys, merged by union-find.
* **Assignment** (`assign.py`): weighted greedy stratified assignment of groups (rare-class holders first), seeded tie-breaks.
* **NER**: WikiANN rows keep ORIGINAL partition from the `source` tag. Duplicate group in several partitions -> earliest of
  train>valid>test keeps it, later copies DROPPED. Conflicting-label duplicates (same raw tokens, different tags) dropped if in
  valid/test. News rows (newsintel_silver, weak_dict) are group-split 80/10/10 on their own (stratified by entity types/source/lang).
* **RE**: groups = normalised `text` (sentence) + near-dup sentences; all pairs of a group in one partition; stratified on relation + source.
* **Evidence**: document partitions kept. Doc components linked by shared normalised sentences (>=30 chars): 9,129 components,
  giant component 4,022/13,478 docs = 29.8% (> 10%) -> **filter policy**: rows of valid/test whose normalised sentence (any length) or a
  near-duplicate sentence occurs in an earlier partition are dropped.
* **Relevance + event type**: ONE grouped split of the 11,240 Pass-1 articles (text = title+"\n"+body from `02_cleaned_articles`).
  Groups = exact + near-dup text, cross-prefix id suffix, same stage-11 incident key (recomputed from `09_located_events`:
  type|subtype|geonames_id|published date; only resolved-location + dated events linked). Strata: event combination + language (0.5 weight).
  Event-type = same partition minus crop-only (11,187 -> 8,950/1,118/1,119 in v3).

## Numbers (rows; test -> train overlap)
| dataset | original (tr/va/te) | v3 (tr/va/te) | dropped | test rows with key in train: original -> v3 |
|---|---|---|---|---|
| NER | 50,130/6,266/6,267 | 38,530/10,965/10,918 | 2,233 dup copies + 17 conflicting = 2,250 | token-seq 1,093 (17.44%) -> 0; normalised 1,113 (17.76%) -> 0 |
| RE | 98,978/12,372/12,373 | 98,978/12,374/12,371 | 0 | sentence 12,017 (97.12%) -> 0; (sent,head,tail) 2,153 (17.40%) -> 0; head/tail pair 5,242 (42.4%) -> 3,554 (28.7%) |
| Evidence | 108,721/13,619/13,469 | 108,721/11,552/11,524 | 3,992 exact + 20 near-dup | 1,898 (14.09%) -> 0 |
| Relevance | 8,992/1,124/1,124 (lineage A) | 8,993/1,123/1,124 | 0 | exact 0 -> 0; near-dup rows 6 (0.53%) -> 0 |
| Event type | 8,949/1,119/1,119 | 8,950/1,118/1,119 | 0 (53 crop-only not in dataset) | exact 0 -> 0; near-dup rows 2 (0.18%) -> 0 |

Other audit results: NER WikiANN partition violations 25,633 rows -> 0. NER cross-partition groups 1,312 -> 0 (53,739 groups; 2,533 with >1 row).
Relevance incident keys spanning partitions 60 -> 0 (of 6,752); cross-prefix suffix groups in >1 partition 2 -> 0.
RE: 19,411 sentence groups (11,380 span partitions originally -> 0).
Relevance lineage-A reconstruction reproduces v0.2: 8,992/1,124/1,124, test 748 pos / 376 neg; event type 8,949/1,119/1,119.

Corpus-wide duplicates (685,214 cleaned articles): 33 duplicate ids; 8 id-suffix groups span prefixes (16 rows) but **0** of them have identical
normalised text; 165 exact-text duplicate groups (337 rows), none across prefixes/sources. Within Pass-1: 3 suffixes appear under 2 prefixes
(2 of them split across partitions originally).
Pass-1 articles: 16 duplicate corpus ids among the 11,256 matched rows (first kept; texts not compared).

## Deviations from 80/10/10 (transparent)
* NER: 61.4/17.5/17.4% — WikiANN original partitions are 30,000/10,000/10,000 and are preserved; news-domain rows are 80/10/10.
  **Bengali NER evaluation shrinks to 273 valid / 278 test sentences (262 + 16 news in test)** because 738/1000 WikiANN-bn test and 743/1000 valid
  sentences duplicate earlier-partition bn sentences (WikiANN itself overlaps). English dominates valid/test (97.5%+). Bn newsintel_silver test = 16.
* RE: 80.0/10.0/10.0. Rare relations (support tr/va/te): HAS_AFFECTED_COUNT 5/1/1, HAS_CROP 11/1/1, HAS_PRODUCTION_AMOUNT 3/0/0.
  Of 19 relation ids, 15 occur in the data; 4 occur nowhere (INVOLVES_PERSON, HAS_DAMAGE_COUNT, ARRESTED_BY, ALIAS_OF).
  Original test had support for 14 relations (none for HAS_AFFECTED_COUNT); v3 test has support for 14 (HAS_AFFECTED_COUNT now 1,
  HAS_PRODUCTION_AMOUNT now 0, since only 3 pairs exist and they share sentences) -> still 5 of 19 relations without test support.
  Classes with <10 test examples: HAS_AFFECTED_COUNT, HAS_CROP, HAS_PRODUCTION_AMOUNT.
* Evidence: 80.0/8.5/8.5 of retained rows; FEVER nearly vanishes from valid/test (37 / 28 rows) because FEVER sentences are reused across documents;
  news-domain valid/test 6,959 / 7,456 rows kept (v2: 7,114 / 7,555).
* Articles: 80.0/10.0/10.0 (8,993/1,123/1,124). Language/source mix per split in the CSV (bn ~77% in all splits; English 23%).
  Event-combination strata balanced to +-1 row except rare combos (crop_report 43/5/5).

## Residual risks (also in audit JSON `residual_risks`)
RE/NER no document ids (same-document leakage unmeasurable; head/tail pair overlap 28.7% remains); NER trigram near-dup ~= exact; silver rows unlinkable to
articles; evidence paraphrases < Jaccard 0.8; incident linking only for resolved-location+dated events (1,783 + 48 events unlinked) and is a heuristic;
no temporal/source holdout (random grouped split; language/source/era confounded); silver labels from non-split-aware teachers (35% unknown provenance);
cross-task overlap: 564 v3 evidence-test documents are relevance-train articles (and 71 relevance-valid) -> end-to-end evaluation contaminated unless a joint split is built;
label ambiguity inside partitions: evidence 3,313 conflicting (target,sentence) keys (639 touch valid/test), RE 191 (40 touch eval), NER 29 train-only.
Vocabulary/threshold provenance: NER weak_dict is a static hand-written constant (code inspection), not derived from articles; NOT verifiable on data -> NOT_RUN.
Original relevance near-dups: 10 (text,partition) node pairs here vs 9 pairs in v0.2; row-level: 6 test rows (0.53%) have a near-dup in train (9 train rows involved in total).

## Decisions needing the owner
1. Accept dropping 2,250 NER / 4,012 evidence rows and the resulting tiny Bengali NER eval (consider a Bengali news NER gold set).
2. Evidence: FEVER nearly absent from eval; confirm news-domain-only reporting for evidence.
3. Joint article-level split across relevance/event/evidence (cross-task contamination) — not done here.
4. A temporal or source-held-out split for relevance/event type (not done).

## Commands
```
R=<private source root>; P=<private out>; M=research_reports/preprint_v0.3/manifests
python -m ml.data_splits build --source-root $R --manifest-dir $M --private-dir $P/splits_v3          # ~6 min (corpus report 3 min; --skip-corpus-report)
python -m ml.data_splits materialize --source-root $R --manifest-dir $M --private-dir $P/rebuild       # verifies sha256 (done: all 4 identical)
python -m ml.data_splits combine --manifest-dir $M --out research_reports/preprint_v0.3/03_SPLIT_MANIFESTS.json
python -m ml.evaluation.audit_leakage_v3 --source-root $R --private-dir $P/splits_v3 --manifest-dir $M \
  --out research_reports/preprint_v0.3/04_POST_REMEDIATION_LEAKAGE_AUDIT.json --stats-csv research_reports/preprint_v0.3/02_SPLIT_STATISTICS_BEFORE_AFTER.csv
python -m pytest tests/test_data_splits_*.py -q      # synthetic: proves code behaviour only
```
Private split files (with text): `<SCRATCH>/private/splits_v3/{ner,re,evidence,relevance,event_type}/{train,valid,test}.jsonl`.
