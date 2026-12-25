# Gold-300 schema reconciliation (v0.3) — DEVELOPER/OWNER DOCUMENT (not for annotators)

Compares the Gold-300 annotation schema (`ANNOTATION_SCHEMA.md`, `gold300-0.1`) with the documented taxonomy,
the Pass-1/Pass-2 schemas, the fields the end-to-end evaluator scores (`ml/evaluation/e2e_v2.py`) and the
published model ontologies. **The owner's academic annotation guidelines are not in the repository; nothing here
invents them.** Status: **aligned** = same concept and values in all four places; **PROPOSED** = a rule or
mapping I (the tooling author) added, needs owner sign-off; **gap** = missing in the gold schema / evaluator /
ontology and not solvable without a decision.

| # | Gold-300 v0.1 field | Taxonomy / extraction docs (`event-taxonomy.md`, `extraction-schema.md`) | Pass-1 / Pass-2 schema (`pass1.py`, `events.py`) | E2E evaluator field (`e2e_v2.py`) | Published model ontology | Status |
|---|---|---|---|---|---|---|
| 1 | `event_present` (bool) | `has_event` | Pass-1 `no_event` | detection gate / `event_type` present | event_detection (binary) | aligned |
| 2 | `event_types` ⊆ {accident, disaster, crime, crop_report} | doc lists `road_accident`, `crime`, `fire_disaster`, `unknown` (stale vs. code) | `accident`, `disaster`, `crop_report`, `crime` (+ `none`) | `event_type` | classifier: 3 labels accident/disaster/crime; crop_report none | aligned with code; taxonomy doc **gap** (mapping road_accident→accident, fire_disaster→disaster is PROPOSED; `unknown` has no gold analogue) |
| 3 | *(none)* subtype | `event_subtype` (free text, e.g. `bus_collision`) | `accident_subtype` {road, rail, industrial, marine, air, other}; `disaster_subtype` {flood, cyclone, earthquake, fire, landslide, storm, tsunami, drought, other}; `crime_subtype` {murder, rape, robbery, assault, kidnapping, arrest, drug_bust, theft, other} | scored: `crime_subtype`, `disaster_subtype` (headline fields); `accident_subtype` listed non-predictable | NER `DISASTER_TYPE`/`CRIME_TYPE` entities; RE `HAS_DISASTER_TYPE`/`HAS_CRIME_TYPE` | **gap**: no gold field. Interim PROPOSED: `CRIME_TYPE`/`DISASTER_TYPE` spans + `SUBTYPE:` note (addendum §C); owner must choose enum + a schema field (`subtypes: {event_type: value}`) |
| 4 | `counts.death_count` | `metrics.death_count` | `AccidentEvent/DisasterEvent.death_count` | `death_count` (numeric, headline) | RE `HAS_DEATH_COUNT` | aligned |
| 5 | `counts.injury_count` | `metrics.injury_count` | `injury_count` (accident, disaster) | `injury_count` (headline) | RE `HAS_INJURY_COUNT` | aligned |
| 6 | `counts.affected_count` | `metrics.affected_count` | `DisasterEvent.affected_count` (+ separate `displaced_count`) | `affected_count` (headline); legacy path maps `displaced_count` → affected | RE `HAS_AFFECTED_COUNT` | aligned; displaced merged into affected = PROPOSED |
| 7 | *(none)* missing/displaced/victim/suspect/arrested counts | `arrest_count`, `victim_count`, `suspect_count` | `missing_count`, `displaced_count`, `victim_count`, `suspect_count`, `arrested_count` | in `FIELD_KIND` but listed non-predictable | none (RE has `HAS_DAMAGE_COUNT`, no victim/arrest counts) | gap by design (PROPOSED scope cut in GUIDELINES §5); owner may add |
| 8 | `location` (verbatim string, one) | `location.{district,division,upazila,location_text}` | `location_text` | `location` via geo resolution, district-level match (`geo_match`) | RE `OCCURRED_IN`; NER `LOCATION` | aligned for text; granularity (district vs upazila) and multi-location articles = **owner decision** |
| 9 | `event_date` (ISO) | `event_date` ISO | `event_date_text` (verbatim, un-normalised) | **not scored** (`OCCURRED_ON` excluded: no comparable silver date) | NER `DATE`; RE `OCCURRED_ON` | **gap** in evaluator: gold date is collected but cannot be scored until a date normaliser + scoring rule exist (PLANNED, not built) |
| 10 | *(none)* vehicles | `entities.vehicles` | `AccidentEvent.vehicles_involved` | `vehicles_involved` (categorical, canonical vocabulary) | NER `VEHICLE`; RE `INVOLVES_VEHICLE` | partial: derivable from `VEHICLE` spans by a (PROPOSED, unwritten) canonicalisation; no direct field |
| 11 | *(none)* weapons | `entities.weapons` | `CrimeEvent.weapons` | non-predictable | **no WEAPON entity type** | gap in ontology, not annotated |
| 12 | `CROP` spans only; crop track separate | – | `CropReport.crop_name`, `area_hectares`, `yield_value`/`yield_unit`, `season`, `production_year` | `crop_name`, `yield_value` (numeric+unit) | NER `CROP`; RE `HAS_CROP`, `HAS_PRODUCTION_AMOUNT` | extension track; fields beyond `CROP` spans are gaps (no yield/area/season field) |
| 13 | `evidence_spans` (char offsets, per type) | `evidence_sentences` | `Pass1Event.evidence_text` (verbatim sentence), `evidence_spans` | evidence-sentence match (strict/relaxed in e2e) | evidence_selection (sentence level) | aligned (sentence-boundary convention PROPOSED) |
| 14 | `entities` (11 types) | `entities.{persons, organizations, locations, vehicles, weapons}` | – | entity F1 (legacy locations only) | NER: PERSON ORG LOCATION DATE NUMBER QUANTITY VEHICLE CROP DISASTER_TYPE CRIME_TYPE FACILITY | aligned with NER ontology; docs list fewer types (persons/orgs/locations/vehicles/weapons) |
| 15 | `relations` (18 + implicit NO_RELATION) | – | – | `COMPARABLE_REL` scores 8 of 19: OCCURRED_IN, INVOLVES_VEHICLE, HAS_CRIME_TYPE, HAS_DISASTER_TYPE, HAS_CROP, HAS_DEATH/INJURY/AFFECTED_COUNT | RE: 19 labels | aligned; 11 labels have no evaluator counterpart (excluded with stated reasons in `EXCLUDED_REL`) |
| 16 | one record per article (main event) | `events: [...]` (0..n per article) | `Pass2Output_*.events: list` | article-level merge (`merge_refs`) | – | PROPOSED: addendum §A (main event; others in `notes`); owner to decide multi-event gold |
| 17 | `notes` | `summary`, `confidence` | `summary`, `confidence` | – | – | summary/confidence intentionally not annotated |

## Tooling consequences (verified by reading the code, not by annotators' use)
- `validate`/`adjudicate`/`evaluate` ignore unknown keys; the export whitelist (`ANNOTATOR_EXPORT_KEYS`) does not
  contain `subtypes`/`vehicles`/`crop_name`, so any extension field needs either an `export.py` change or a
  sidecar file. No such change was made (existing files untouched).
- `e2e_v2` headline fields `crime_subtype`, `disaster_subtype`, `vehicles_involved`, `crop_name`, `yield_value`
  therefore **cannot be scored against Gold-300 v0.1**; only event type, death/injury/affected counts, location
  (string match in `gold300.evaluate`, not the geo-resolution of `e2e_v2`) and evidence spans can.
- `gold300.evaluate` location accuracy is normalised string equality; `e2e_v2` uses geo-resolution at district
  level. Reported numbers from the two are not comparable until one convention is chosen (owner decision).
- `common.shingles` (used by the v0.1 and v0.3 samplers' dedup/grouping) tokenises with `\w+`, which splits
  Bengali words at vowel signs/virama (e.g. `সড়ক` → `সড`, `ক`). Near-dup/grouping thresholds were therefore not
  word-level. The v0.3 pool builder's training-overlap checks use a Bengali-aware tokenizer; a post-hoc
  word-level pairwise check of the 270 selected articles found max Jaccard 0.061 (3-word) / 0.032 (5-word).

## Guideline decisions that need the owner's academic guidelines (not invented here)
1. Definition of a reportable event (follow-ups, forecasts, retrospectives, protests/political violence, accidents vs crimes, negligence).
2. Fire/explosion mapping (accident vs disaster) and whether the 3-label classifier taxonomy should absorb `crop_report`.
3. Subtype inventory (use teacher enums vs the academic one) and whether subtypes are scored.
4. Count semantics: cumulative vs per-event, lower bounds, missing/presumed dead, injured-later-died, children/ethnic groups.
5. Location granularity (upazila/district/division), dateline vs event site, multiple sites, non-BD events.
6. Date resolution (relative dates, publication-date fallback) and whether dates are scored at all.
7. Evidence unit (sentence vs minimal span), multi-sentence evidence, title as evidence.
8. Entity guidelines: titles/honorifics, nested/overlapping mentions, pronouns/anaphora, transliteration variants, Bengali inflection suffixes.
9. Relation scope (intra-sentence only vs cross-sentence), direction conventions, which of the 19 relations are in scope.
10. Multi-event articles: one record or many; which event carries the counts.
11. Duplicate/syndicated articles and corrections.
12. Annotator qualification, training and number of annotators (2 + adjudicator is a PROPOSED default), adjudicator independence.
13. Agreement gate (metric, threshold, subset), and what is done if the gate fails.
14. Handling of distressing content, skip policy, compensation (ethics-board/IRB requirements are the owner's).
15. Licensing: whether article text may be shown to external annotators and whether gold text may ever be released (IDs/hashes only by default).
16. Whether `crop_report` gold is annotated in the headline pass or a later extension pass.
17. Which evaluator (e2e_v2 strict/relaxed vs `gold300.evaluate`) is the single frozen scorer.

## Minimal proposed additions (all new files; nothing applied)
- `GUIDELINES_v03_ADDENDUM.md` (annotator-facing, PROPOSED rules A–G).
- If the owner approves subtype/vehicle/crop scoring: add `subtypes`, `vehicles`, `crop_name` to the schema,
  to `ANNOTATOR_EXPORT_KEYS` and to `validate.py`/`evaluate.py` — a code change, intentionally NOT made here.
