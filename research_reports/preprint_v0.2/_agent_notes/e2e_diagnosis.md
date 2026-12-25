# Static root-cause analysis — historical end-to-end scores

Scope: STATIC code reading only. No real data/checkpoints were available; **no real-data number is computed or invented here.**
Historical values (docs/models/evaluation-status.md:141-148, 7,012 aligned pairs, vs LLM **silver**, not gold):
event-type acc 0.772 · field exact-match 0.132 · relation F1 0.032 · location F1 (exact) 0.016 — status `HISTORICAL UNVERIFIED` until re-run.

Files: evaluator `ml/evaluation/evaluate_all.py` (EV), predictor `pipelines/extraction_pipeline.py` (PL), silver schemas `newsintel_staging/schemas/events.py` (SCH), gazetteer `newsintel_staging/geo/gazetteer.py`, location resolver `newsintel_staging/pipeline/location.py` (LOC).

Status key: **C** = CONFIRMED_BY_CODE, **R** = REFUTED_BY_CODE, **D** = CANNOT_DETERMINE_WITHOUT_DATA (mechanism exists in code; magnitude/prevalence needs data).

## 0. Facts about the prediction side that shape every metric
* PL emits **exactly one record per article** (`extract_event`, PL:338-387, `"w"` write mode at PL:~540). It is NOT per-event. The silver side has 1..n events per article (events.py:212-246 wrappers; EV:127-131).
* Prediction `attributes` holds rule-extracted **ints** (PL:189-200, `parse_number` PL:182-186 handles Bengali digits) OR relation **tail text spans** (PL:358-363, Bengali surface strings such as `হত্যা`, `ধান`). Rule extraction is skipped for sentences with no NER entity (PL:347 `if not ents: continue` precedes `apply_rules` at PL:351).
* `attributes.setdefault` (PL:356): first sentence wins; no event-level association of numbers.
* `locations` = every LOCATION span in the article, deduped, **inflected surface forms** (`সাভারে`) (PL:380; NER first-subtoken aggregation PL:~103).
* Event type comes from the 3-label classifier (`LABELS=("accident","disaster","crime")`, ml/models/event_classification/schema.py:11) when `event_type_scores.parquet` exists (PL:228-236), else keyword triggers (PL:240-248) which *can* output `crop_report`; otherwise `"unknown"` (PL:374).
* Notebook 10 drops crop_report from the classifier ("only 57 silver examples", notebooks/colab_generic_ie/10*.ipynb cell id bb815737aef8).

## 1. Event-type accuracy 0.772 (the only "healthy" metric)
| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| 1a | crop_report silver can never be predicted by the 3-label classifier → guaranteed errors counted in denominator | **C** (mechanism) / D (share) | schema.py:11; EV:226-227 counts every pair; share = (#crop_report refs)/7,012 needs data |
| 1b | merge_silver majority vote makes multi-type articles score only one of their events; ties resolved by first-inserted (`Counter.most_common`) | **C** | EV:133-136; PL emits ONE type/article so a multi-type article can be right for at most one of its events |
| 1c | `"unknown"` predictions (no trigger, no classifier row) counted wrong | **C** | PL:374 vs EV:226 |
| 1d | Several predictions per article all scored vs one merged ref | **R** for PL output (one record/article, PL:338-387); **D** if preds file contains duplicate article_ids (re-runs appended elsewhere) | EV:147-150 pairs every pred |
| 1e | Silver `event_type` string/case mismatches | **R** | Literal types events.py:99,135,163,193; `norm()` lower/strip EV:36-37 |
| 1f | Accuracy is inflated by class imbalance (majority class) | D | needs class counts; v2 reports per-class P/R/F1 |
Net: 0.772 is plausibly a *fair-ish* number; the evaluator artefacts (1a,1b) bias it **down**. v2 reports supported-class accuracy, crop_report separately, per-class P/R/F1.

## 2. JSON field exact-match 0.132
| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| 2a | Categorical values in different languages/vocabularies: silver are English enums (`murder`, `flood`; events.py:49-76) or free English text (`Aman paddy`); predictions are Bengali tails (`হত্যা`, `ধান`) from WEAK_DICTS | **C** | PL:119-124, PL:358-363 vs events.py:49-76; compared by string equality EV:346 |
| 2b | Bengali digits / non-numeric text: relation-derived counts (`"৩"`, `"৩ জন"`) vs silver ints; string equality | **C** (for relation-derived values) / **R** for rule-derived (ints; PL:182-186, 351-356) | EV:345-346 `norm(str)`; EV:36-37 norm doesn't map digits |
| 2c | Fields compared as strings (`"3"` vs `"3.0"`, float yields) | **C** (mitigated only for integral floats via `_sanitize`, EV:64-65; 20.5 vs "20" fails) | EV:50-71, 346 |
| 2d | Gold = union over ALL events of the article; "any gold hit" | **C** (inflates when events differ; deflates nothing) | EV:133-144, 346 |
| 2e | Prediction attribute only set if sentence has an NER entity / first sentence wins | **C** | PL:347, 356 |
| 2f | Schema/name incompatibility: pred `deaths/injuries/affected/crime_type/crop/vehicles` vs silver `death_count/…` | **R** (FIELD_KEYS maps them, EV:328-336) — except `vehicles_involved`, `accident_subtype`, `missing_count`, `*_victim/suspect/arrested_count`, `displaced_count` (only via `affected`), `weapons`, `area_hectares` which are **not scored at all** (silent coverage gap) | EV:328-336 |
| 2g | `production_amount`: silver `yield_value` carries units in a separate `yield_unit` (e.g. "lakh tonnes"); prediction is a bare number from `NUM (টন|মণ|হেক্টর)` — units mix tonnes/maund/hectare | **C** | events.py:~146-156, PL:200 |
| 2h | Empty-gold fields are skipped (denominator = refs with the field) | **C** (a denominator choice, not a bug; coverage not reported) | EV:342-343 |
| 2i | Partial matching hides near-misses | **R** for fields (no partial), applies to location/relations | EV:346 |
Net: dominant cause is 2a (+2b for relation-derived values). v2 canonicalizes vocab/numbers and reports coverage + unscored fields.

## 3. Relation F1 0.032
| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| 3a | Gold relations are synthesized from silver **fields** (FIELD2REL); count relations get numeric tails (`HAS_DEATH_COUNT,"3"`) while predicted tails are NER text spans | **C** | EV:278-299 vs PL:293-307 (tail=`ent["text"]`) |
| 3b | Rule RE (`TYPE2REL`) can only emit entity-type relations (OCCURRED_IN, INVOLVES_VEHICLE, HAS_CROP, HAS_*_TYPE…), **never** HAS_*_COUNT; only the RE model could | **C** | PL:254-262, 300-307 |
| 3c | Gold includes relations with no silver counterpart in pred vocabulary: `INVOLVES_PERSON/ORG` (silver has counts, not names; EV:292 + SCH), `OCCURRED_ON` (verbatim `event_date_text`), `HAS_PRODUCTION_AMOUNT` (units) | **C** (OCCURRED_ON / PRODUCTION_AMOUNT); `persons/organizations` keys are absent in silver so no gold is created (**R** for persons/orgs actually inflating gold) | EV:278-293 |
| 3d | Language/script mismatch of tails (English silver vs Bengali tails) | **C** | PL:119-124 vs events.py |
| 3e | Substring tail matching (`"1" in "12"`) inflates scores slightly | **C** (direction: up) | EV:302-303 |
| 3f | Empty-gold ⇒ recall 1.0 / empty-pred ⇒ precision 1.0 convention, macro-avg of per-pair F1 | **C** (mixed direction; with a long gold list and few preds it pulls the mean down via many zero-F1 pairs) | EV:306-309, 319-320 |
| 3g | Merged gold from all events vs one predicted event | **C** | EV:296-299 with merge EV:133-144 |
| 3h | Duplicated gold from alias keys (`death_count` + `deaths` both → same relation) — set dedupes | **R** | EV:298-299 set |
| 3i | Fraction of RE-model relations that are correct / label-set mismatch with FIELD2REL | D | needs RE labels + data |
v2 scores only relations whose gold exists in silver (OCCURRED_IN, INVOLVES_VEHICLE, HAS_CRIME_TYPE, HAS_DISASTER_TYPE, HAS_CROP, HAS_DEATH/INJURY/AFFECTED_COUNT) and lists exclusions with reasons in the JSON (`relation_scope`).

## 4. Location entity F1 (exact) 0.016
| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| 4a | Script/language mismatch: silver `location_text` is LLM output ("English-output instructions", LOC:123-126 comment) e.g. `"Savar, Dhaka"`; prediction is Bengali inflected spans (`সাভারে`) | **C** (mechanism) / D (share of Bengali silver) | EV:244; LOC:123-126; PL:380 |
| 4b | Gold is ONE whole string (often multi-part "Savar, Dhaka"), prediction is a set of single-place spans → set equality essentially impossible | **C** | EV:208-218 (no comma splitting), 192-203 |
| 4c | Gazetteer/district resolution unused by evaluator (silver s09 `location_mention.district` never loaded; EV:79-89 reads only s05/s06/s07/pass2 parquets) | **C** | EV:82; LOC:~280-285 writes s09 |
| 4d | Inflection (`সাভারে`, `ঢাকায়`) not stripped; norm() = NFC+lower only | **C** | EV:36-37 |
| 4e | Precision diluted: pred lists every LOCATION in the article (all sentences) | **C** | PL:380 |
| 4f | Silver alias keys (`district`, `place`) absent in Pass-2 rows → only `location_text` used | **C** | EV:243, SCH |
| 4g | Empty-gold pairs counted with prec 0 / F1 0 when pred non-empty (and F1 1.0 when both empty) | **C** | EV:200-203, 247-252 (unlike fields, no skip) |
| 4h | Gazetteer `_normalize_token` uses `\w`, which drops Bengali vowel signs/combining marks (`ঢাকায় সাভারে`→`ঢকয সভর`) → Bengali lookups collide / rely on `_BN_PLACE_MAP` | **C** (verified by running `re.sub` in the container; consistent on index and query so lookups still self-match, but it weakens Bengali-name disambiguation); not evaluator-related | gazetteer.py:71,96-98; only ~550 BD.txt rows carry Bengali alternates |
| 4i | Gazetteer coverage of upazila/locality names | D | needs data |
v2: language-aware resolution via bundled BD.txt (`GeoIndex`, mark-safe key + consonant-skeleton for ADM1/ADM2) with Bengali→English map; reports `exact` (canonical string) and `relaxed` (district/gazetteer match) side by side.

## 5. Other findings
* Pairing silently drops silver articles with no prediction and predictions with no silver (EV:147-150) → v2 reports both counts (`input.*`).
* `evidence_text`/fuzzy fallback (EV:105-181) is unused when ids match; if it ever ran, 1:1 greedy "used" set would mis-pair — irrelevant when article_ids are stamped.
* Aggregation: legacy location/relation = macro mean of per-pair F1; fields = micro. v2 reports micro and macro + coverage and bootstrap CIs (articles resampled, seed 13).

## 6. Synthetic-fixture demonstration (SYNTHETIC — tests/test_e2e_v2.py, 3 hand-written pairs; NOT real results)
Extraction in the fixture is correct but written with Bengali script/digits/inflections:

| config | type acc | field match | relation F1 | location F1 |
|---|---|---|---|---|
| 0 legacy (original arithmetic) | 0.667 | 0.000 | 0.000 | 0.000 |
| 1 v2 engine, legacy semantics | 0.667 | 0.000 | 0.000 | 0.000 |
| 2 + normalization | 0.667 | 0.750 | 0.727 | 0.500 |
| 3 + event-level alignment | 1.000 | 1.000 | 0.889 | 0.667 |
| 4 + relaxed (= full v2) | 1.000 | 1.000 | 1.000 | 1.000 |

`test_legacy_scoring_reproduces_original_evaluator_arithmetic` executes the **unmodified** `evaluate_all.py` on a synthetic random fixture and asserts `legacy_scoring` matches its summary JSON (type acc, entity F1 exact/partial, relation F1, field match).

## 7. Commands for the owner (Drive data; run in Colab/local with data synced)
Inputs: `artifacts/generic/sample_extracted_events.jsonl` (notebook 07 output) and Pass-2 silver parquets in `data/staging/` (`s05_pass2_*`, `s06_*`, `s07_*`, `s07b_*`; dryruns auto-skipped). Optionally add `--silver` of the s09 located parquet to use resolved districts (files must carry `article_id`, nested `event`, `location_mention`).
```bash
cd <repo>                       # Newsintel-AI-Master
export R=/content/drive/MyDrive/newsintel-ai
# OLD + NEW + diagnostic ablation on identical inputs, with bootstrap CIs
python -m ml.evaluation.e2e_v2 \
  --predictions $R/artifacts/generic/sample_extracted_events.jsonl \
  --silver $R/data/staging \
  --out research_reports/preprint_v0.2/e2e_v2_real --bootstrap 1000 --seed 13
# optional: silver incl. gazetteer-resolved s09 district hints (pass the parquet directly)
python -m ml.evaluation.e2e_v2 --predictions $R/artifacts/generic/sample_extracted_events.jsonl \
  --silver $R/data/staging/09_located_events.parquet --out research_reports/preprint_v0.2/e2e_v2_real_s09
# original evaluator for the historical numbers (unchanged): run notebook 08 / ml/evaluation/evaluate_all.py
```
Read in order: `e2e_v2_summary.json` (`legacy` block must reproduce ~0.772/0.132/0.032/0.016 ± the data version; `v2.headline`, `v2.event_type`, `v2.fields.{exact,relaxed}`, `v2.relation_scope`), `diagnostic_ablation.csv` (cumulative rows 0-4 + `loo_*` rows = evaluator-artifact vs genuine-error attribution), `errors_*.csv`, `type_confusion.csv`.
If `legacy` ≠ historical numbers, the preds/silver versions differ from the original run (CANNOT_DETERMINE until compared; don't report as verified).
Caveats: silver ≠ gold; relaxed variants (10% numeric tolerance, district-level geo match, vocab canonicalization) are lenient by design — report exact+relaxed together; the gazetteer is BD.txt (Bengali alternates only for ~550 rows) plus a 90-entry Bengali map, so unresolved Bengali localities fall back to canonical-string equality.
