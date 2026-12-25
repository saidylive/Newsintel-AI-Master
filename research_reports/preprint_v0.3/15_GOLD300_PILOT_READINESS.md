# 15 — Gold-300 pilot readiness (v0.3)

**Evidence status: PROVISIONAL (engineering). No human gold label exists. Nothing below is a measured model result.
Silver/teacher/rule labels are not gold, and the held-out gold test (and the pilot) must not be used during model
development, threshold selection or evaluator tuning.** Selection was done with the documented rule strata only;
no model, threshold or test result influenced which articles were chosen.

## 1. What exists

| Item | Location | Status |
|---|---|---|
| v0.1 tooling (sample/export/validate/agreement/adjudicate/evaluate) | `ml/evaluation/gold300/*.py` (unchanged) | VERIFIED: 27 existing synthetic tests pass |
| Real-corpus pool builder (accepted/rejected pools, rule strata, training-overlap exclusion) | `ml/evaluation/gold300/build_pools.py` | NEW; run on the real corpus |
| Language-quota wrapper sampler + inclusion probabilities + private export | `ml/evaluation/gold300/sampling_v03.py` | NEW; equals the v0.1 sampler when the language quota is off (test) |
| Schema/taxonomy/evaluator/ontology reconciliation + owner-decision list | `ml/evaluation/gold300/SCHEMA_RECONCILIATION_v03.md` | NEW (PROPOSED mappings flagged) |
| Annotator-facing addendum (PROPOSED rules A–G) | `ml/evaluation/gold300/GUIDELINES_v03_ADDENDUM.md` | NEW, DRAFT, untested; not the owner's academic guidelines |
| Tests | `tests/test_gold300_pilot_v03.py` (11 tests; synthetic data only) | VERIFIED: `pytest tests/test_gold300_*.py tests/test_gold300_pilot_v03.py -q` → 38 passed |
| Non-private manifests (no article text) | `research_reports/preprint_v0.3/manifests/gold300_selection_manifest.json`, `gold300_exclusions.json` | NEW |
| PRIVATE selection / annotator exports / keys / Label-Studio files | `<private>/gold300/` (outside the repo; article text) | NEW; **never commit, never copy to research_reports** |
| Human annotations, κ/α, adjudicated gold | – | **MISSING** (no human has labelled anything) |

## 2. Selection run (seed 20260101, PROVISIONAL)

Inputs (sha256 in the manifest): `02_cleaned_articles.parquet` (685,214 rows), `02b_prefilter_decisions.parquet`.
Pools: **rule-accepted** = prefilter `kept=True` (46,110); **rule-rejected** = `kept=False` (639,104).
Command and parameters are in `_agent_notes/gold300_v03.md`. `candidate_stratum` is a **rule-derived sampling aid,
never a label**; annotators check every article from scratch and never see strata or pools.

Stratum rules (PROPOSED, documented in `build_pools.py`): accepted → the single keyword-hit type; several types →
`embedding_top_type` if among them, else a seeded hash tie-break; no keyword type → embedding hits; none →
`non_target`. Rejected → `embedding_top_type` if `embedding_top_score ≥ language threshold − 0.10` (0.60 en / 0.72 bn;
the 0.10 "near-miss" margin is PROPOSED), else `non_target`. Eligibility also requires 50–1,000 words (upper bound
PROPOSED, annotation feasibility) and a non-duplicated article id.

### 2.1 Per-cell result (selected / requested; English count in parentheses)

| pool | stratum | pilot | test | eligible pop. bn / en (after exclusions) |
|---|---|---|---|---|
| rule_accepted | accident | 5/5 (en 0) | 25/25 (en 0) | 7,293 / 0 |
| rule_accepted | disaster | 5/5 (0) | 25/25 (0) | 9,175 / 0 |
| rule_accepted | crime | 5/5 (0) | 25/25 (0) | 16,887 / 0 |
| rule_accepted | crop_report (extension) | 5/5 (0) | 25/25 (0) | 1,468 / 0 |
| rule_accepted | non_target | **0/5** | **0/25** | 0 / 0 |
| rule_rejected | accident | 5/5 (2) | 25/25 (6) | 1,936 / 10 |
| rule_rejected | disaster | 5/5 (2) | 25/25 (8) | 17,362 / 22 |
| rule_rejected | crime | 5/5 (2) | 25/25 (8) | 3,157 / 26 |
| rule_rejected | crop_report (extension) | 5/5 (2) | 25/25 (8) | 3,923 / 13 |
| rule_rejected | non_target | 5/5 (2) | 25/25 (8) | 587,475 / 7,080 |
| **total** | | **45/50** (en 10) | **225/250** (en 38) | |

Pilot and test are disjoint by article and by incident group (270 articles in 270 groups; one article per group).
The crop_report cells are a **separate extension track**: the headline set is
the accident/disaster/crime/non_target cells; gold articles labelled crop_report-only are excluded from the headline
by `gold300.evaluate`. Headline-stratum cells: 35 pilot + 175 test selected; crop_report-stratum cells: 10 pilot +
50 test selected (stratum is a sampling aid; the gold label decides).

### 2.2 Shortfalls (reported, not refilled)
1. **rule_accepted × non_target: 0/30 (5 pilot + 25 test).** By construction of the prefilter every kept article
   carries at least one keyword or embedding type, so this cell is empty. Non-events inside the accepted pool
   will appear in the target cells (the teacher's no-event rate on the labelled subset was 34.1% — HISTORICAL,
   CLAUDE.md) and annotators decide. Owner decision needed (§8).
2. **English quota (target ≥ 30% per cell; PROPOSED): not met.** English = 48/270 = 17.8% (pilot 10/45 = 22.2%,
   test 38/225 = 16.9%). **All 1,842 English prefilter-kept articles are already in the teacher/training tables, so the rule-accepted pool has 0 eligible
   English articles** (all 1,842 are in `03_pass1_results` and `task1_relevance_dataset`). English gold therefore comes only from the
   rule-rejected pool, whose English near-miss target cells are tiny (10 / 22 / 26 / 13 eligible for
   accident / disaster / crime / crop_report); accident test got 6 of the 8 minimum (shortfall 2).
   This is a data limitation, not a sampling bug: **no clean English article that passes the prefilter exists in this
   corpus**, so English performance on typical prefilter-accepted English news cannot be measured on this gold set.
3. Total 270 of 300 requested (30 missing, all from item 1).

### 2.3 Language, source, era mix (counts; PROVISIONAL)
- Language: bn 222 (82.2%), en 48 (17.8%); corpus is 98.4% Bengali (674,575 bn / 10,639 en). English is deliberately
  over-sampled → use `weight_*` / `pi_*` in the manifest for population-level estimates.
- Source (pilot / test): bdnews24 20 / 106, prothomalo 14 / 65, bdpratidin 1 / 16, thedailystar 5 / 18,
  thefinancialexpress 2 / 13, unknown 3 / 7 (newagebd: 0). The accepted pool is dominated by the large Bengali outlets;
  English comes from thedailystar / thefinancialexpress / unknown.
- Publication year (test): 2009–2025, with 2023–2025 = 75/225 (33%); pilot 2008–2025 (2023–2025 = 18/45).
  3 test articles have no parseable year. Median length ≈ 215 (pilot) / 221 (test) words (≈ 278 mean over all 270).
- Source/era imbalance is a property of the corpus; no re-balancing was applied.

### 2.4 Inclusion probabilities
Per (pool, stratum, language) cell the manifest stores the eligible population N, n_pilot, n_test and approximate
π (= n / N; test uses N − n_pilot) and weights (1/π). Examples: accepted×crime×bn π_test = 25/16,887 − 5 = 0.0015;
rejected×non_target×bn π_test = 3×10⁻⁵; rejected×accident×en π_test = 0.75. π is approximate (the
over-sample → dedup → group filters are treated as random) and strata are rule aids: **headline claims about the
whole corpus need the weights; per-stratum/per-language rows need none.**

## 3. Exclusions applied (counts exactly as computed)

Persisted as salted hashes (no text) in `manifests/gold300_exclusions.json`; the private salt and the id mapping are
in the private dir.

| Check | Scope | Count |
|---|---|---|
| Corpus rows | – | 685,214 |
| Article ids occurring more than once in the cleaned corpus (removed entirely) | corpus-wide | 66 rows |
| Ids in any teacher/training table (03, 04, 05, 06, 07, 07b, 08, 09, distill task1–4, evidence_{train,valid,test} `document_id`, `llm_calls.jsonl`) | corpus-wide | 32,728 distinct ids; 21,227 found in the corpus; **20,815 newly excluded** after other filters |
| Id hash-suffix shared with a training article (cross-prefix duplicate) | corpus-wide | 3 further articles (21,232 matched by the rule in total, 32,725 suffixes) |
| `body_hash` / `url` equal to a training article | corpus-wide | 0 further (all matches already excluded by id) |
| Length outside 50–1,000 words | corpus-wide | 8,503 |
| **Eligible after corpus-wide exclusions** | | **655,827** |
| 5-word-shingle Jaccard ≥ 0.8 with a training article body | drawn candidates only (5,588) | 1 removed |
| 3-word-shingle Jaccard ≥ 0.4 with a training article body (PROPOSED incident-sibling proxy) | drawn candidates only | 7 removed |
| Exact normalised-sentence overlap with id-less NER (`newsintel_silver`, `weak_dict`), RE (`newsintel_silver`) or evidence (`newsintel`) training rows | drawn candidates only; 60,465 silver sentences | 75 removed |
| Within-selection exact/near duplicates (v0.1 rules) | candidates | exact 0, near-dup 2 dropped; 5,586 articles in 5,580 groups |

Independent re-check after selection (separate script, raw tables): 0 of the 270 selected ids occur in any of the
training/teacher tables; 0 share an id suffix with one; 0 selected hashes occur in the exclusion list; maximum
word-level pairwise Jaccard among the 270 selected is 0.061 (3-word) and 0.032 (5-word).

### Residual overlap risks (cannot be excluded or not checked)
- **The incident table `11_incidents_*.parquet` is not in the intake**, so incident membership of training articles is
  unknown; only text-similarity siblings are caught (7 candidates). Same-incident articles with different wording
  can remain.
- Near-duplicate checks against training articles were run for the drawn candidates (≈ 5.6k), not for all 655,827
  eligible articles; selection is made from the checked candidates, so selected articles were checked.
- NER `weak_dict` / `newsintel_silver` and RE `newsintel_silver` rows carry no ids: exact sentence matches were
  removed, paraphrases/partial sentences were not.
- XLM-R pre-training data may contain these articles (unknowable). WikiANN/DocRED/FEVER/HotpotQA text was not compared.
- `llm_calls.jsonl` had 1 unparseable line (skipped; reported in the private pool manifest).
- Training-set definition is "everything the teacher/pipeline labelled or any distill dataset used" — wider than the
  v0.2 lineage-A definition, deliberately conservative.
- Articles not in the training tables can still be about the same incident as a training article (see first bullet).

## 4. Annotation package (PRIVATE; never in the repo)
`<private>/gold300/annotator_pilot/` (45 articles) and `annotator_test/` (225): `annotator_*.jsonl|csv`,
`labelstudio_config.xml`, `labelstudio_tasks_*.json`, `ANNOTATION_SCHEMA.md`, `GUIDELINES.md`,
`GUIDELINES_v03_ADDENDUM.md`. Keys (`keys/key_*_PRIVATE.json`) hold original ids, strata, pools, groups and rule
signals and live outside the export dirs. Opaque ids = SHA-256 of (private release salt + original id). Verified: no
original id, group id or stratum/pool/rule-signal key in any export file (the word "silver" occurs once, inside a
news article about jewellery). The Label Studio route has no result→JSONL converter (known v0.1 gap); use the
JSONL/CSV route.

## 5. Workflow (gates are PROPOSED)
1. **Owner decisions** (§8) and the academic guidelines → freeze `GUIDELINES.md` + addendum as v0.2.
2. **Pilot (45)**: two independent annotators (`a01`, `a02`; human ids only) label all 45; `validate` each file.
3. **Agreement gate (PROPOSED)**: κ ≥ 0.70 on `event_present`, α ≥ 0.667 on `event_types`, reported with bootstrap CIs
   (n = 45 ⇒ wide CIs; treat as a sanity check, not a certification). Failing → revise guidelines, re-annotate a fresh
   pilot sample (new seed, never the test set).
4. Pilot disagreements are adjudicated; guideline changes are recorded; pilot articles are **excluded from test metrics**.
5. **Test (225)**: two independent annotators per article, `validate`, `agreement` (report before adjudication),
   third-annotator adjudication of disagreements (`adjudicate queue` / `merge`).
6. **Single frozen evaluation**: freeze models, thresholds, evaluator and commit/bundle hashes *before* the test is
   opened; run `evaluate` once per frozen system. No tuning on test; any re-run is reported as such.

## 6. Exact commands (private paths shown as `$P`; seed/salt in the private dir)
```bash
# validate (exit 1 on errors)
python -m ml.evaluation.gold300 validate --annotations a01_pilot.jsonl --export $P/annotator_pilot/annotator_pilot.jsonl --report validate_a01.json
# inter-annotator agreement
python -m ml.evaluation.gold300 agreement --a a01_pilot.jsonl --b a02_pilot.jsonl --bootstrap 1000 --seed 20260101 --report agreement_pilot.json
# adjudication: queue -> adjudicator fills `adjudication`, writes decisions JSONL (full annotation + adjudicator_id) -> merge
python -m ml.evaluation.gold300 adjudicate queue --a a01_test.jsonl --b a02_test.jsonl --export $P/annotator_test/annotator_test.jsonl --out queue_test.jsonl
python -m ml.evaluation.gold300 adjudicate merge --a a01_test.jsonl --b a02_test.jsonl --export $P/annotator_test/annotator_test.jsonl --decisions decisions_test.jsonl --out gold_test.jsonl
# single frozen evaluation (refuses label_provenance != human_gold)
python -m ml.evaluation.gold300 evaluate --gold gold_test.jsonl --predictions frozen_predictions.jsonl --key $P/keys/key_test_PRIVATE.json --bootstrap 1000 --seed 20260101 --report eval_test.json
```
Prediction rows need `article_id` (the **opaque** id), `event_types`, optional `location`, `counts`, `evidence_spans`
(char offsets into the exported body). Mapping model outputs to opaque ids uses the private key.
The commands were exercised end-to-end only on **synthetic** annotations (`test_cli_validate_agreement_adjudicate_evaluate_synthetic`);
that is tooling verification, not an empirical result.

## 7. Effort estimate (ESTIMATE, not measured)
Existing v0.1 estimate 5–8 min/article scaled to 270 articles: pilot 45 × 2 annotators ≈ 7.5–12 h; test 225 × 2
≈ 37.5–60 h; adjudication ≈ 6–12 h; guideline revision ≈ 4–8 h ⇒ **≈ 55–92 person-hours**. If full entity + relation
annotation (11 types / 18 relations) is required for every article, time per article may be 2–3× higher
(UNMEASURED); measure on the pilot before committing.

## 8. Owner decisions needed
1. Accept 270 (45 + 225), or reallocate the 30 empty accepted×non_target slots (e.g. to rejected×non_target or to
   accepted target cells), or define the accepted non-target cell differently. Not done automatically.
2. English: accept 17.8% from the rejected pool only; widen the near-miss margin (0.10 → more English candidates but weaker
   "near-miss" meaning); or collect fresh English articles (the only way to get clean rule-accepted English test data).
3. Supply the academic annotation guidelines; resolve the 17 decision points in `SCHEMA_RECONCILIATION_v03.md`
   (subtype/vehicle/crop fields need a schema + code change the owner must approve).
4. Agreement gate thresholds, annotator recruitment/qualification, IRB/ethics sign-off, licence check for showing
   article text to annotators, and where the private export is hosted.
5. Which scorer is the frozen one (`gold300.evaluate` string-match location vs `e2e_v2` geo/relaxed matching).
6. Confirm PROPOSED parameters: near-miss margin 0.10, 50–1,000-word window, 30% English target, 5-word/3-word thresholds,
   sibling proxy 0.4.

## 9. Ethics
Articles are real news about killings, sexual violence, child victims and mass-casualty disasters. Provide content
warnings and a skip option (addendum §G), allow breaks, avoid copying text out of the tool, store the private export
access-controlled, and release only hashed ids (never text) subject to source licences. Reporting on named victims and
suspects: annotate only what the article states; do not look up persons.

## 10. Reproducibility
Seed 20260101; selection id hash `92479dd642514bb8b3d9b39cf3b79e920ea5ff724787c4026b44d350e9b4df51`; input and pool
sha256 in the manifest. Re-running with the same inputs and private salt reproduces the selection (tested on synthetic data;
the real run takes ≈ 1.5 min for pools and ≈ 5.5 min for sampling). The v0.1 `sampling.sample` cannot do language
quotas; the wrapper reuses its parameters, quota loader, union-find grouping and the `common` dedup helpers.
Known limitation of the reused `common.shingles`: its `\w+` tokeniser fragments Bengali words (dedup/grouping thresholds
were not word-level); the training-overlap checks use a Bengali-aware tokeniser and the post-hoc word-level check above
found no near-duplicate/sibling pair within the selection.
