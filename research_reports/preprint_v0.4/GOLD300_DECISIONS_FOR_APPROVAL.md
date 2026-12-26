# Gold-300 and annotation decisions — consolidated sheet for owner approval (v0.4)

**Status of every item: NEEDS OWNER APPROVAL. No decision has been taken, no annotation has started, and no human gold exists.** 36 decisions in 7 groups; machine-readable twin: `GOLD300_DECISIONS.json` (`approved: null` until you fill it).

Sources consolidated: D1–D6 of `preprint_v0.3/15_GOLD300_PILOT_READINESS.md` §8; the 17 decision points of `ml/evaluation/gold300/SCHEMA_RECONCILIATION_v03.md` ("Guideline decisions that need the owner's academic guidelines") and its gap table; the PROPOSED rules A–G of `GUIDELINES_v03_ADDENDUM.md`; new items for the Bengali NER subset and the evaluator review (group G).

## 0. The owner's academic annotation guidelines are NOT in the repository
They were never seen and nothing here invents their content. Every rule in `GUIDELINES.md`, the addendum and `bn_ner_gold/ANNOTATION_GUIDELINES_bn_ner.md` that is marked PROPOSED was written by the tooling author. Please supply (or confirm absent) these passages — each maps to the decisions given:

| # | passage needed from the academic guidelines | decisions |
|---|---|---|
| 1 | Definition of a reportable event (follow-ups, forecasts, retrospectives, protest/political violence, negligence) | DEC-16 |
| 2 | Fire/explosion mapping (accident vs disaster) and whether `crop_report` belongs to the classifier taxonomy | DEC-06, DEC-16 |
| 3 | Subtype inventory (and whether subtypes are scored) | DEC-07 |
| 4 | Count semantics: cumulative vs per-event, lower bounds, missing/presumed dead, injured-later-died, group victims | DEC-10 |
| 5 | Location granularity (upazila/district/division), dateline vs event site, multiple sites, non-BD events | DEC-12 |
| 6 | Date resolution (relative dates, publication-date fallback) and whether dates are scored | DEC-11 |
| 7 | Evidence unit (sentence vs minimal span, multi-sentence evidence, title as evidence) | DEC-17 |
| 8 | Entity rules: titles/honorifics, nested/overlapping mentions, pronouns/anaphora, transliteration variants, Bengali inflection suffixes | DEC-13, DEC-33, DEC-34 |
| 9 | Relation scope (intra- vs cross-sentence, direction conventions, which of the 19 relations are in scope) | DEC-14 |
| 10 | Multi-event handling and duplicate/syndicated articles | DEC-15, DEC-16 |
| 11 | Annotator qualification, training, number of annotators, adjudicator independence | DEC-22 |
| 12 | Agreement metric, threshold, subset and failure procedure | DEC-18–DEC-21 |
| 13 | Ethics/IRB requirements, wellbeing and compensation policy | DEC-23 |

## Summary

| group | topic | decisions |
|---|---|---|
| A | Sampling quotas, English share, empty accepted × non_target cell | 6 (DEC-01–DEC-06) |
| B | Schema fields (subtype, vehicle, crop name, counts, dates, location, entities, relations, events) | 11 (DEC-07–DEC-17) |
| C | Agreement gates | 4 (DEC-18–DEC-21) |
| D | Annotator qualification, ethics/IRB, licence for showing text, hosting | 4 (DEC-22–DEC-25) |
| E | Frozen scorer | 2 (DEC-26–DEC-27) |
| F | Evaluation protocol | 3 (DEC-28–DEC-30) |
| G | Independent Bengali news NER subset and evaluator-review procedure | 6 (DEC-31–DEC-36) |
| | **total** | **36** |

How to answer: edit `GOLD300_DECISIONS.json` (`approved: true`, `approved_option: "a"`) or reply with ids and option letters. The recommended default is only a recommendation; its consequence is stated for each item.


## Group A — Sampling quotas, English share, empty accepted × non_target cell

### DEC-01 — Accept 270 instead of 300, or fill the empty accepted × non_target cell

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.1 / D1
* **Context:** By construction of the prefilter every kept article carries a keyword/embedding type, so rule_accepted × non_target has 0 eligible articles: 0/30 slots (5 pilot + 25 test). Selected 270 (45 pilot + 225 test). Non-events inside the accepted pool will appear in the target cells (teacher no-event rate on the labelled subset 34.1%, HISTORICAL) and annotators decide `event_present`.
* **Options:**
  * `a` Accept 270 (45 + 225); non-events in accepted target cells are captured by annotators' event_present=false  ← *recommended*
  * `b` Reallocate the 30 slots to rule_rejected × non_target
  * `c` Reallocate the 30 slots to the accepted target cells (accident/disaster/crime)
  * `d` Redefine the accepted non-target cell as 'accepted articles the annotators judge no-event' and oversample accepted target cells accordingly (requires a two-phase design)
* **Recommended default:** `a` — **consequence:** Total stays 270. The detection false-positive rate on prefilter-accepted articles is estimated only from annotator no-event rates, with no dedicated stratum; document it as a limitation.

### DEC-02 — English share of the gold set

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.2 / D2
* **Context:** Target ≥30% English per cell (PROPOSED) is not met: English = 48/270 = 17.8% (pilot 10/45, test 38/225). All 1,842 English prefilter-kept articles are already in teacher/training tables, so the rule-accepted pool has 0 eligible English articles; English comes only from the rejected near-miss pool (eligible 10/22/26/13 for accident/disaster/crime/crop_report; accident test got 6 of 8).
* **Options:**
  * `a` Accept 17.8%, report English as exploratory (rejected-pool near-misses only)  ← *recommended*
  * `b` Widen the near-miss margin 0.10 → larger (more English candidates, weaker 'near-miss' meaning)
  * `c` Collect fresh English articles outside the corpus (the only way to get clean rule-accepted English test data)
  * `d` Drop the English claim from the manuscript
* **Recommended default:** `a` — **consequence:** English metrics are labelled exploratory with explicit population caveats; a fresh English sample remains a separate future item (owner action, needs sources + licences).

### DEC-03 — Confirm PROPOSED sampling parameters

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.6 / D6
* **Context:** Near-miss margin 0.10 below the language threshold (0.60 en / 0.72 bn); eligibility 50–1,000 words; 5-word Jaccard ≥0.8 near-duplicate and 3-word Jaccard ≥0.4 incident-sibling proxy against training bodies; English target 30%; equal per-cell quotas (pilot 5/cell, test 25/cell).
* **Options:**
  * `a` Confirm all as is  ← *recommended*
  * `b` Change specific values (state which)
* **Recommended default:** `a` — **consequence:** Selection stays reproducible with the recorded seed 20260101; any change requires re-running pool+sampling (≈7 min) and a new selection hash.

### DEC-04 — Incident-sibling leakage: obtain the incident table

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §3 residual risks
* **Context:** `11_incidents_*.parquet` was not in the intake, so incident membership of training articles is unknown; only text-similarity siblings (7 candidates removed) are caught. Same-incident articles with different wording can remain in the gold set.
* **Options:**
  * `a` Provide the incident table and re-run the exclusion before annotation starts  ← *recommended*
  * `b` Proceed with the text-similarity proxy and state the residual risk
  * `c` Annotators flag 'same incident as another article' in notes; post-hoc exclusion
* **Recommended default:** `a` — **consequence:** Removes the main residual overlap path before any annotator time is spent; if not available choose (b) and never claim leakage-free evaluation.

### DEC-05 — Pilot/test split and fate of pilot articles

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §5
* **Context:** Pilot 45 and test 225 are disjoint by article and incident group. Proposed: pilot articles are excluded from all reported test metrics; if the agreement gate fails the pilot is re-drawn with a new seed and never from the test set.
* **Options:**
  * `a` Keep 45/225, pilot excluded from test metrics, re-draw on gate failure  ← *recommended*
  * `b` Use pilot articles in the final evaluation after guideline freeze
  * `c` Different split sizes (state)
* **Recommended default:** `a` — **consequence:** Keeps pilot annotations separate from the final benchmark as required; final gold n = 225 (<300).

### DEC-06 — crop_report in headline pass or extension track

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #16
* **Context:** The deployed event classifier has 3 labels (accident/disaster/crime); crop_report is not supported. The crop cells (10 pilot + 50 test selected) are an extension track and excluded from the headline by `gold300.evaluate`.
* **Options:**
  * `a` Extension track (annotated, scored separately)  ← *recommended*
  * `b` Headline (needs a 4-label classifier)
  * `c` Do not annotate crop_report
* **Recommended default:** `a` — **consequence:** Headline = accident/disaster/crime/non_target cells (35 pilot + 175 test); crop results reported separately.


## Group B — Schema fields (subtype, vehicle, crop name, counts, dates, location, entities, relations, events)

### DEC-07 — Subtype field and inventory

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #2,#3; ADDENDUM §C
* **Context:** Gold-300 v0.1 has no subtype field. The teacher schema has accident {road, rail, industrial, marine, air, other}, disaster {flood, cyclone, earthquake, fire, landslide, storm, tsunami, drought, other}, crime {murder, rape, robbery, assault, kidnapping, arrest, drug_bust, theft, other}; the evaluator scores `crime_subtype` and `disaster_subtype` as headline fields. Interim addendum §C: CRIME_TYPE/DISASTER_TYPE spans + `SUBTYPE:` note.
* **Options:**
  * `a` Add a `subtypes` field with the teacher enums (needs schema + export/validate/evaluate code change)  ← *recommended*
  * `b` Use the academic inventory (needs the owner's guideline passage)
  * `c` Keep spans + `SUBTYPE:` note only; do not score subtypes
  * `d` Both: teacher enums now, academic mapping later
* **Recommended default:** `a` — **consequence:** Enables scoring of crime_subtype/disaster_subtype against gold; requires a code change that this package deliberately did not make; the mapping road_accident→accident, fire_disaster→disaster in the older taxonomy doc stays PROPOSED.

### DEC-08 — Vehicle field

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #10
* **Context:** `vehicles_involved` is a headline evaluator field (canonical vocabulary) but Gold-300 has only VEHICLE entity spans, no field.
* **Options:**
  * `a` Add `vehicles` (list of canonical vocabulary values) to the schema
  * `b` Derive from VEHICLE spans with a canonicalisation map (to be written and approved)  ← *recommended*
  * `c` Do not score vehicles against gold
* **Recommended default:** `b` — **consequence:** No schema change; needs an approved canonical vocabulary mapping; scored vehicles inherit span-annotation noise.

### DEC-09 — Crop name, yield, area, season fields

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #12
* **Context:** Only CROP spans exist for the crop track; `crop_name`, `yield_value`/unit are evaluator headline fields; area, season, production_year have no gold field.
* **Options:**
  * `a` Add `crop_name`, `yield_value`, `yield_unit` (extension track only)
  * `b` Spans only; no crop fields scored  ← *recommended*
  * `c` Full crop schema incl. area/season/production year
* **Recommended default:** `b` — **consequence:** Crop track limited to span-level evidence; crop field metrics reported as NOT EVALUATED against gold.

### DEC-10 — Count semantics and scope

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #4,#6,#7; ADDENDUM §B
* **Context:** Cumulative vs per-event counts, lower bounds ('at least N'), missing/presumed dead, injured-later-died, children/ethnic groups, `affected_count` merging displaced/stranded (PROPOSED merge; teacher keeps `displaced_count`). missing/displaced/victim/suspect/arrested counts are not annotated (PROPOSED scope cut). Addendum §B proposes: lower bound → N + note LOWER_BOUND, vague counts → null + VAGUE_COUNT.
* **Options:**
  * `a` Keep addendum §B rules and the scope cut (death, injury, affected only)  ← *recommended*
  * `b` Add missing/displaced/victim/suspect/arrested counts
  * `c` Use the owner's count semantics (needs guideline passage)
* **Recommended default:** `a` — **consequence:** Death/injury/affected remain comparable with the evaluator; the other count types stay non-scored.

### DEC-11 — Dates: annotate, resolve, score?

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #6,#9
* **Context:** `event_date` is collected as ISO but the evaluator does not score dates (no comparable silver date; no date normaliser). Resolution of relative dates and publication-date fallback unspecified (v0.1: resolve only if the article date is in the text, else null).
* **Options:**
  * `a` Annotate `event_date` but do not score; report as descriptive  ← *recommended*
  * `b` Build a date normaliser + scoring rule first, then score
  * `c` Drop `event_date` from annotation
* **Recommended default:** `a` — **consequence:** No date claims in the paper; no extra annotation burden removed.

### DEC-12 — Location granularity, multiple sites, scoring unit

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #8,#5
* **Context:** Gold `location` is one verbatim string; the evaluator matches at district level through geo resolution, `gold300.evaluate` uses normalised string equality. Multi-site and dateline-vs-event-site cases are unspecified.
* **Options:**
  * `a` Keep one verbatim event-site string; add `district` (normalised) as a second field for scoring  ← *recommended*
  * `b` Keep one verbatim string only
  * `c` Allow multiple locations (list)
* **Recommended default:** `a` — **consequence:** Scoring on district avoids string-variant noise; requires a schema/code change and gazetteer-based normalisation (not performed).

### DEC-13 — Entity annotation rules (titles, nesting, anaphora, transliteration, Bengali suffixes)

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #11,#14; guideline decision 8
* **Context:** The 11-type ontology exists (PERSON ORG LOCATION DATE NUMBER QUANTITY VEHICLE CROP DISASTER_TYPE CRIME_TYPE FACILITY); there is no WEAPON type. Rules on titles/honorifics, nested mentions, pronouns, transliteration variants and suffixes are PROPOSED (GUIDELINES §6; bn NER guideline).
* **Options:**
  * `a` Adopt the PROPOSED rules (flat spans, no titles, suffix stays on the token, no pronouns)  ← *recommended*
  * `b` Adopt the owner's academic rules
  * `c` Add WEAPON as a 12th type (ontology change, retraining)
* **Recommended default:** `a` — **consequence:** Entity annotation is consistent between Gold-300 and the Bengali NER subset; WEAPON stays unannotated.

### DEC-14 — Relation scope

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #15; guideline decision 9
* **Context:** 19 relation labels; only 8 are scored by the evaluator (OCCURRED_IN, INVOLVES_VEHICLE, HAS_CRIME_TYPE, HAS_DISASTER_TYPE, HAS_CROP, HAS_DEATH/INJURY/AFFECTED_COUNT); 11 have no evaluator counterpart. Proposed: intra-sentence only, direction per label; NO_RELATION implicit.
* **Options:**
  * `a` Annotate only the 8 evaluator-comparable relations, intra-sentence  ← *recommended*
  * `b` Annotate all 18 labels intra-sentence
  * `c` Include cross-sentence relations
  * `d` No relation annotation in Gold-300
* **Recommended default:** `a` — **consequence:** Halves relation annotation time; the other 11 relation labels remain NOT EVALUATED against gold.

### DEC-15 — Multi-event articles

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #16; ADDENDUM §A
* **Context:** v0.1 has one record per article (main event); the extraction schema has 0..n events. Addendum §A: counts/location/date for the main event (headline event, else first); others in `notes` as OTHER_EVENT.
* **Options:**
  * `a` Main event only + OTHER_EVENT notes  ← *recommended*
  * `b` Annotate every event as a separate record (schema change)
  * `c` Exclude multi-event articles from the benchmark
* **Recommended default:** `a` — **consequence:** Per-field metrics evaluate the main event; multi-event handling by the model is not measured.

### DEC-16 — What counts as a reportable event; fire/explosion mapping; syndicated and retrospective articles

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** guideline decisions 1, 2, 11
* **Context:** Follow-ups, forecasts, retrospectives, protest/political violence, negligence; fire/explosion → disaster (PROPOSED, accident+disaster only if both aspects are reported); duplicates/syndicated copies annotated independently with SEEN_BEFORE; events outside Bangladesh annotated with NON_BD.
* **Options:**
  * `a` Keep GUIDELINES §2–3 and addendum §D–E as PROPOSED
  * `b` Replace with the owner's definition (needs guideline passage)  ← *recommended*
* **Recommended default:** `b` — **consequence:** Event_present labels are only as valid as the definition; (a) is usable for a pilot but must be frozen before the test.

### DEC-17 — Evidence unit

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION #13; guideline decision 7
* **Context:** Sentence vs minimal span, multi-sentence evidence, title as evidence; terminal-punctuation convention is PROPOSED.
* **Options:**
  * `a` Sentence-level spans including terminal punctuation  ← *recommended*
  * `b` Minimal spans
  * `c` Owner's definition
* **Recommended default:** `a` — **consequence:** Compatible with the sentence-level evidence_selection model.


## Group C — Agreement gates

### DEC-18 — Agreement gate for the Gold-300 pilot

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §5; guideline decision 13
* **Context:** PROPOSED: Cohen's κ ≥ 0.70 on `event_present` and Krippendorff α ≥ 0.667 on `event_types` (n = 45, bootstrap CIs; wide). Failing → revise guidelines and re-annotate a fresh pilot sample (new seed).
* **Options:**
  * `a` κ ≥ 0.70 / α ≥ 0.667 as proposed  ← *recommended*
  * `b` Stricter (κ ≥ 0.80)
  * `c` Report only; no hard gate
* **Recommended default:** `a` — **consequence:** Pilot is a sanity check, not a certification; a failed gate costs a re-draw.

### DEC-19 — Agreement reporting and gate for the test set

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §5
* **Context:** Report κ/α and span F1 before adjudication; no pass/fail threshold defined for test; adjudication by a third annotator.
* **Options:**
  * `a` Report only, with CIs; disagreements adjudicated by a third annotator  ← *recommended*
  * `b` Set a minimum κ for the test and re-annotate below it
* **Recommended default:** `a` — **consequence:** Avoids re-annotating after seeing test disagreements (which would be a form of tuning).

### DEC-20 — Agreement gate for the Bengali NER subset

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** new in v0.4
* **Context:** Entity-level exact F1 and token κ between two annotators (script provided). No threshold defined.
* **Options:**
  * `a` Gate on a pilot of 30 sentences: entity F1 ≥ 0.80 and token κ(type) ≥ 0.80, otherwise revise guideline  ← *recommended*
  * `b` Report only
  * `c` Other thresholds (state)
* **Recommended default:** `a` — **consequence:** Needs 30 of the 300 sentences as a pilot and a replacement draw; protects the guideline from drifting during the main run.

### DEC-21 — Evaluator-validation gate

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 08 §4–5
* **Context:** Protocol §4.4 pre-set action level: 6-class κ < 0.6 → revise guideline and re-review disagreements before quoting evaluator metrics; per-rule acceptance requires Wilson lower bound ≥ 0.8.
* **Options:**
  * `a` Keep as pre-registered  ← *recommended*
  * `b` Change thresholds (state)
* **Recommended default:** `a` — **consequence:** The pre-registered rule stays unchanged; any change after seeing data would be flagged.


## Group D — Annotator qualification, ethics/IRB, licence for showing text, hosting

### DEC-22 — Annotator qualification, training, number

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §7; guideline decision 12
* **Context:** PROPOSED default: 2 independent annotators per article + a third adjudicator (independent of both). Needs Bengali fluency; no qualification test defined; guideline training session not specified.
* **Options:**
  * `a` 2 + adjudicator, native-level Bengali, a 10-item qualification test on SYNTHETIC items, one training session  ← *recommended*
  * `b` 3 annotators per article with majority vote
  * `c` Owner's protocol
* **Recommended default:** `a` — **consequence:** Effort ≈ 55–92 person-hours for Gold-300 (ESTIMATE, UNMEASURED); NER subset ≈ 5–10 h per annotator (ESTIMATE).

### DEC-23 — Ethics / IRB sign-off and wellbeing policy

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.4, §9; guideline decision 14
* **Context:** Articles cover killings, sexual violence, child victims, mass-casualty disasters. Content warning, skip option (`SKIPPED_DISTRESS`), breaks, no copying of text; compensation unspecified; ethics-board requirement is the owner's.
* **Options:**
  * `a` Obtain ethics/IRB (or documented exemption) before annotation starts; adopt addendum §G  ← *recommended*
  * `b` Proceed under institutional policy without a separate review (state basis)
* **Recommended default:** `a` — **consequence:** Blocks starting annotation until a document exists; nothing was started.

### DEC-24 — Licence check for showing article text to annotators/reviewers

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.4; guideline decision 15
* **Context:** Sources: bdnews24, prothomalo, bdpratidin (+ thedailystar, thefinancialexpress for English). Licence status for showing text to external people (annotators, evaluator reviewers) is unverified. Released artifacts contain ids/hashes only.
* **Options:**
  * `a` Verify terms per source before sharing any text; use only in-house annotators until verified  ← *recommended*
  * `b` Obtain written permission from the outlets
  * `c` Show sentence-level text only (shorter excerpts)
* **Recommended default:** `a` — **consequence:** Reviewer/annotator files stay private; external recruitment is blocked until verified.

### DEC-25 — Hosting and access control of private exports

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.4
* **Context:** Private exports, keys and reviewer files hold article text. Where they are hosted and who may open them is unspecified.
* **Options:**
  * `a` Access-controlled private storage with an access log; annotators get only their own file  ← *recommended*
  * `b` Annotation platform with per-user views (Label Studio config exists; no result→JSONL converter)
* **Recommended default:** `a` — **consequence:** Simple; no platform dependency; keeps annotator files physically separate from keys and adjudication.


## Group E — Frozen scorer

### DEC-26 — Which scorer is the frozen one

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §8.5; guideline decision 17
* **Context:** `gold300.evaluate` (event type, counts, location string match, evidence spans) vs `e2e_v2` strict/relaxed with geo resolution. Numbers from the two are not comparable. e2e headline fields crime_subtype, disaster_subtype, vehicles_involved, crop_name, yield_value cannot be scored against Gold-300 v0.1.
* **Options:**
  * `a` `gold300.evaluate` frozen for the gold evaluation; e2e_v2 reported only against silver  ← *recommended*
  * `b` e2e_v2 (needs the schema extensions in group B)
  * `c` Both, reported separately and never compared
* **Recommended default:** `a` — **consequence:** Clean separation between silver-agreement metrics and human-gold metrics; subtype/vehicle/crop fields not scored against gold unless group B is approved.

### DEC-27 — Frozen scorer: location matching convention

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** SCHEMA_RECONCILIATION tooling consequences
* **Context:** String equality vs district-level geo match.
* **Options:**
  * `a` District-level normalised match (needs the group-B location field)  ← *recommended*
  * `b` String equality
* **Recommended default:** `a` — **consequence:** Reduces spelling noise; requires the gazetteer step documented before the test opens.


## Group F — Evaluation protocol

### DEC-28 — What is frozen before the test set opens

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §5.6
* **Context:** Models, thresholds, evaluator, commit/bundle hashes, scorer version must be frozen before any gold test article is scored; `evaluate` runs once per frozen system, re-runs are reported as such.
* **Options:**
  * `a` Freeze list + SHA-256 written to a signed manifest before unblinding  ← *recommended*
  * `b` Freeze only model checkpoints
* **Recommended default:** `a` — **consequence:** Prevents tuning on test; makes the final result auditable.

### DEC-29 — Reporting protocol and permitted claims

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §2.4
* **Context:** Per-language and per-source metrics with CIs; Horvitz–Thompson weights for population statements; unweighted for per-stratum; no claim of 'leakage-free evaluation' (residual risks listed); silver, public-benchmark, rule-derived and human gold reported in separate columns.
* **Options:**
  * `a` As stated  ← *recommended*
  * `b` Weaker: report unweighted only
  * `c` Add a source-independent holdout (needs additional data)
* **Recommended default:** `a` — **consequence:** Manuscript statements link to artifacts; the gold result will be n ≤ 225 with wide CIs for rare strata.

### DEC-30 — Use of gold test results after the first run

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 15 §5.6
* **Context:** If results are poor, may the guideline or models be changed and re-scored on the same test? Proposed: no; a new test draw would be needed.
* **Options:**
  * `a` No re-scoring after changes; new draw required  ← *recommended*
  * `b` Allow with explicit 'tuned on test' labelling
* **Recommended default:** `a` — **consequence:** Protects the independence of the benchmark.


## Group G — Independent Bengali news NER subset and evaluator-review procedure

### DEC-31 — Bengali NER subset: show sentence only or the whole article

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** new in v0.4
* **Context:** The 300-sentence export contains the sentence only (tokens). Context (the article) could resolve ORG/FACILITY/LOCATION ambiguity but raises licence exposure and annotation time.
* **Options:**
  * `a` Sentence only  ← *recommended*
  * `b` Sentence + the article (private link)
* **Recommended default:** `a` — **consequence:** Faster, lower licence exposure; some ambiguity flagged with `GUIDE?` and measured in agreement.

### DEC-32 — Bengali NER subset: strata and quotas

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** new in v0.4
* **Context:** Sampled 50 per cell for 3 sources × (weak-dictionary hit / no hit) = 300 sentences; equal per source although the corpus is not (bdnews24 384k, prothomalo 181k, bdpratidin 90k eligible); one sentence per article; 8–60 tokens; seed 20260401.
* **Options:**
  * `a` Accept (equal quotas; weights available in the private key)  ← *recommended*
  * `b` Proportional to the corpus
  * `c` Change the dictionary-hit share
* **Recommended default:** `a` — **consequence:** Dictionary-hit sentences make up 50% of the subset (only 4.0% of qualifying frame sentences are dict-hit: 7,064 of 177,657), so unweighted results over-represent domain terms; use weights for corpus statements.

### DEC-33 — Bengali NER: name boundaries for places and facilities

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** guideline §4, §6
* **Context:** Whether words such as জেলা/উপজেলা/বিভাগ/সিটি করপোরেশন belong to LOCATION spans; whether named highways with hyphens (ঢাকা-চট্টগ্রাম মহাসড়ক) are one FACILITY span including the hyphen token.
* **Options:**
  * `a` Not part of LOCATION; named road = one FACILITY span incl. hyphen (as in the guideline)  ← *recommended*
  * `b` Include administrative-unit words in the span
  * `c` Annotate the two end places as LOCATION and the road word as O
* **Recommended default:** `a` — **consequence:** Matches the draft guideline; the previous silver/weak data follow a different convention (single-token, no unit words), so metrics against model outputs trained on them will measure the convention gap too.

### DEC-34 — Bengali NER: NUMBER vs QUANTITY, ages, titles, ORG for police/RAB, nesting

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** guideline §4, §6; model README
* **Context:** PROPOSED: NUMBER = bare numeral/number word (incl. classifier-attached ৩৫টি, ages in parentheses); QUANTITY = number + separate unit/currency (২ লাখ টাকা, ৩৫ বছর); titles excluded from PERSON; generic institution words (পুলিশ, র‍্যাব) = ORG; flat non-nested spans. The model README calls NUMBER/QUANTITY a known fuzzy boundary.
* **Options:**
  * `a` Adopt as drafted  ← *recommended*
  * `b` Change specific rules (state)
  * `c` Owner's guideline
* **Recommended default:** `a` — **consequence:** Fixes conventions before the pilot; agreement per type is reported so weak rules show up.

### DEC-35 — Evaluator-validation review: reviewer recruitment and the 100-case set

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** 08 §4
* **Context:** Two bilingual reviewers + a third adjudicator are needed; the same 100 cases and private key from v0.3 are used (no resampling). Reviewer files carry article excerpts (licence, group D).
* **Options:**
  * `a` Two reviewers + third adjudicator from the in-house team, none the author of the evaluator or silver prompts  ← *recommended*
  * `b` External reviewers after licence clearance
* **Recommended default:** `a` — **consequence:** Starts as soon as two eligible people exist; no external text sharing.

### DEC-36 — Source-independent / temporal holdout for the Bengali NER subset

* **Status:** NEEDS OWNER APPROVAL  ·  **Covers:** new in v0.4
* **Context:** The subset samples the same three outlets as training; it is not a source-independent holdout. A source-independent test needs an outlet not in training (none exists in the corpus with Bengali volume: thedailystar/financialexpress/newagebd are English).
* **Options:**
  * `a` Keep the three-outlet subset; add a later temporal holdout from the same outlets (post-dated articles) if available  ← *recommended*
  * `b` Collect a fresh Bengali outlet (owner action, licence)
* **Recommended default:** `a` — **consequence:** The subset is reported as 'independent of the training articles', not 'source-independent'.


## Coverage map

* v0.3 §8 items: 1→DEC-01 · 2→DEC-02 · 3→DEC-07…DEC-17 (+ academic guideline passages above) · 4→DEC-18, DEC-22…DEC-25 · 5→DEC-26, DEC-27 · 6→DEC-03.
* SCHEMA_RECONCILIATION guideline decisions 1–17: 1→DEC-16 · 2→DEC-06, DEC-16 · 3→DEC-07 · 4→DEC-10 · 5→DEC-12 · 6→DEC-11 · 7→DEC-17 · 8→DEC-13 · 9→DEC-14 · 10→DEC-15 · 11→DEC-16 · 12→DEC-22 · 13→DEC-18, DEC-19 · 14→DEC-23 · 15→DEC-24 · 16→DEC-06 · 17→DEC-26.
* Gap-table rows: subtype→DEC-07 · vehicles→DEC-08 · crop fields→DEC-09 · counts→DEC-10 · dates→DEC-11 · location→DEC-12 · entities/WEAPON→DEC-13 · relations→DEC-14 · multi-event→DEC-15.
* Addendum rules A–G: A→DEC-15 · B→DEC-10 · C→DEC-07 · D, E→DEC-16 · F (GUIDE? notes)→DEC-22 · G→DEC-23.