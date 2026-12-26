# Gold-300: decision matrix for owner approval (concise)

**All 36 decisions remain PENDING (`approved: null`).** Nothing below has been decided, assumed or applied. Full context, options and consequences: `GOLD300_DECISIONS_FOR_APPROVAL.md` / `GOLD300_DECISIONS.json`.

## Standing constraints (not decisions)
- **No human annotation starts** until (a) your academic annotation guidelines are reconciled with the repository schema, (b) ethics/IRB and permission to show article text to annotators are resolved (DEC-23, DEC-24), and (c) the decisions marked BLOCKS ANNOTATION below are approved.
- **Pilot/test separation is preserved:** 45 pilot and 225 held-out test articles are disjoint; pilot annotators must not see the test set; pilot annotations are never used to select models or thresholds for the final benchmark; no model is evaluated on the gold test during development.
- **No artificial annotations:** silver labels are never relabelled as human gold; no LLM-generated judgments are used as gold.
- The academic annotation guidelines are not in the repository; the passages needed from them are listed in the full sheet.

## Matrix

| ID | Grp | Decision | Recommended default | Consequence of the default | Blocks annotation? (my classification; adjust) | Status |
|---|---|---|---|---|---|---|
| DEC-01 | A | Accept 270 instead of 300, or fill the empty accepted × non_target cell | Accept 270 (45 + 225); non-events in accepted target cells are captured by annotators' event_present=false | Total stays 270. The detection false-positive rate on prefilter-accepted articles is estimated only from annotator no-event... | no | PENDING |
| DEC-02 | A | English share of the gold set | Accept 17.8%, report English as exploratory (rejected-pool near-misses only) | English metrics are labelled exploratory with explicit population caveats; a fresh English sample remains a separate future item... | no | PENDING |
| DEC-03 | A | Confirm PROPOSED sampling parameters | Confirm all as is | Selection stays reproducible with the recorded seed 20260101; any change requires re-running pool+sampling (≈7 min) and a new... | no | PENDING |
| DEC-04 | A | Incident-sibling leakage: obtain the incident table | Provide the incident table and re-run the exclusion before annotation starts | Removes the main residual overlap path before any annotator time is spent; if not available choose (b) and never claim... | yes | PENDING |
| DEC-05 | A | Pilot/test split and fate of pilot articles | Keep 45/225, pilot excluded from test metrics, re-draw on gate failure | Keeps pilot annotations separate from the final benchmark as required; final gold n = 225 (<300). | no | PENDING |
| DEC-06 | A | crop_report in headline pass or extension track | Extension track (annotated, scored separately) | Headline = accident/disaster/crime/non_target cells (35 pilot + 175 test); crop results reported separately. | no | PENDING |
| DEC-07 | B | Subtype field and inventory | Add a `subtypes` field with the teacher enums (needs schema + export/validate/evaluate code change) | Enables scoring of crime_subtype/disaster_subtype against gold; requires a code change that this package deliberately did not... | yes | PENDING |
| DEC-08 | B | Vehicle field | Derive from VEHICLE spans with a canonicalisation map (to be written and approved) | No schema change; needs an approved canonical vocabulary mapping; scored vehicles inherit span-annotation noise. | yes | PENDING |
| DEC-09 | B | Crop name, yield, area, season fields | Spans only; no crop fields scored | Crop track limited to span-level evidence; crop field metrics reported as NOT EVALUATED against gold. | yes | PENDING |
| DEC-10 | B | Count semantics and scope | Keep addendum §B rules and the scope cut (death, injury, affected only) | Death/injury/affected remain comparable with the evaluator; the other count types stay non-scored. | yes | PENDING |
| DEC-11 | B | Dates: annotate, resolve, score? | Annotate `event_date` but do not score; report as descriptive | No date claims in the paper; no extra annotation burden removed. | yes | PENDING |
| DEC-12 | B | Location granularity, multiple sites, scoring unit | Keep one verbatim event-site string; add `district` (normalised) as a second field for scoring | Scoring on district avoids string-variant noise; requires a schema/code change and gazetteer-based normalisation (not performed). | yes | PENDING |
| DEC-13 | B | Entity annotation rules (titles, nesting, anaphora, transliteration, Bengali suffixes) | Adopt the PROPOSED rules (flat spans, no titles, suffix stays on the token, no pronouns) | Entity annotation is consistent between Gold-300 and the Bengali NER subset; WEAPON stays unannotated. | yes | PENDING |
| DEC-14 | B | Relation scope | Annotate only the 8 evaluator-comparable relations, intra-sentence | Halves relation annotation time; the other 11 relation labels remain NOT EVALUATED against gold. | yes | PENDING |
| DEC-15 | B | Multi-event articles | Main event only + OTHER_EVENT notes | Per-field metrics evaluate the main event; multi-event handling by the model is not measured. | yes | PENDING |
| DEC-16 | B | What counts as a reportable event; fire/explosion mapping; syndicated and retrospective articles | Replace with the owner's definition (needs guideline passage) | Event_present labels are only as valid as the definition; (a) is usable for a pilot but must be frozen before the test. | yes | PENDING |
| DEC-17 | B | Evidence unit | Sentence-level spans including terminal punctuation | Compatible with the sentence-level evidence_selection model. | yes | PENDING |
| DEC-18 | C | Agreement gate for the Gold-300 pilot | κ ≥ 0.70 / α ≥ 0.667 as proposed | Pilot is a sanity check, not a certification; a failed gate costs a re-draw. | no | PENDING |
| DEC-19 | C | Agreement reporting and gate for the test set | Report only, with CIs; disagreements adjudicated by a third annotator | Avoids re-annotating after seeing test disagreements (which would be a form of tuning). | no | PENDING |
| DEC-20 | C | Agreement gate for the Bengali NER subset | Gate on a pilot of 30 sentences: entity F1 ≥ 0.80 and token κ(type) ≥ 0.80, otherwise revise guideline | Needs 30 of the 300 sentences as a pilot and a replacement draw; protects the guideline from drifting during the main run. | no | PENDING |
| DEC-21 | C | Evaluator-validation gate | Keep as pre-registered | The pre-registered rule stays unchanged; any change after seeing data would be flagged. | no | PENDING |
| DEC-22 | D | Annotator qualification, training, number | 2 + adjudicator, native-level Bengali, a 10-item qualification test on SYNTHETIC items, one training session | Effort ≈ 55–92 person-hours for Gold-300 (ESTIMATE, UNMEASURED); NER subset ≈ 5–10 h per annotator (ESTIMATE). | yes | PENDING |
| DEC-23 | D | Ethics / IRB sign-off and wellbeing policy | Obtain ethics/IRB (or documented exemption) before annotation starts; adopt addendum §G | Blocks starting annotation until a document exists; nothing was started. | yes | PENDING |
| DEC-24 | D | Licence check for showing article text to annotators/reviewers | Verify terms per source before sharing any text; use only in-house annotators until verified | Reviewer/annotator files stay private; external recruitment is blocked until verified. | yes | PENDING |
| DEC-25 | D | Hosting and access control of private exports | Access-controlled private storage with an access log; annotators get only their own file | Simple; no platform dependency; keeps annotator files physically separate from keys and adjudication. | yes | PENDING |
| DEC-26 | E | Which scorer is the frozen one | `gold300.evaluate` frozen for the gold evaluation; e2e_v2 reported only against silver | Clean separation between silver-agreement metrics and human-gold metrics; subtype/vehicle/crop fields not scored against gold... | no | PENDING |
| DEC-27 | E | Frozen scorer: location matching convention | District-level normalised match (needs the group-B location field) | Reduces spelling noise; requires the gazetteer step documented before the test opens. | no | PENDING |
| DEC-28 | F | What is frozen before the test set opens | Freeze list + SHA-256 written to a signed manifest before unblinding | Prevents tuning on test; makes the final result auditable. | no | PENDING |
| DEC-29 | F | Reporting protocol and permitted claims | As stated | Manuscript statements link to artifacts; the gold result will be n ≤ 225 with wide CIs for rare strata. | no | PENDING |
| DEC-30 | F | Use of gold test results after the first run | No re-scoring after changes; new draw required | Protects the independence of the benchmark. | no | PENDING |
| DEC-31 | G | Bengali NER subset: show sentence only or the whole article | Sentence only | Faster, lower licence exposure; some ambiguity flagged with `GUIDE?` and measured in agreement. | no | PENDING |
| DEC-32 | G | Bengali NER subset: strata and quotas | Accept (equal quotas; weights available in the private key) | Dictionary-hit sentences make up 50% of the subset (only 4.0% of qualifying frame sentences are dict-hit: 7,064 of 177,657), so... | no | PENDING |
| DEC-33 | G | Bengali NER: name boundaries for places and facilities | Not part of LOCATION; named road = one FACILITY span incl. hyphen (as in the guideline) | Matches the draft guideline; the previous silver/weak data follow a different convention (single-token, no unit words), so... | no | PENDING |
| DEC-34 | G | Bengali NER: NUMBER vs QUANTITY, ages, titles, ORG for police/RAB, nesting | Adopt as drafted | Fixes conventions before the pilot; agreement per type is reported so weak rules show up. | no | PENDING |
| DEC-35 | G | Evaluator-validation review: reviewer recruitment and the 100-case set | Two reviewers + third adjudicator from the in-house team, none the author of the evaluator or silver prompts | Starts as soon as two eligible people exist; no external text sharing. | no | PENDING |
| DEC-36 | G | Source-independent / temporal holdout for the Bengali NER subset | Keep the three-outlet subset; add a later temporal holdout from the same outlets (post-dated articles) if... | The subset is reported as 'independent of the training articles', not 'source-independent'. | no | PENDING |

Counts by group: {'A': 6, 'B': 11, 'C': 4, 'D': 4, 'E': 2, 'F': 3, 'G': 6}; total 36; approved 0.
