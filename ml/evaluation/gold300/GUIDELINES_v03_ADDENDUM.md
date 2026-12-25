# Gold-300 guidelines — v0.3 ADDENDUM (DRAFT, PROPOSED, untested)

Status: **every rule below is PROPOSED** by the tooling author to close gaps between `GUIDELINES.md` v0.1
and the project taxonomy / extraction schema. They are NOT the owner's academic annotation guidelines
(those are not in the repository and have not been seen). Where the owner's guidelines disagree, the
owner's guidelines win and this file must be revised before the pilot starts. Offsets and field formats
are unchanged: `ANNOTATION_SCHEMA.md` (`gold300-0.1`).

## A. Multiple events in one article
Annotate `location`, `event_date` and `counts` for the **main event** = the event the headline is about; if
unclear, the first-reported one. Record each further distinct event in `notes` as
`OTHER_EVENT: <type> | <one-line description>`. Evidence spans and event types still cover all events.

## B. Counts
- Use the number the article states for the main event. Bengali digits/words are converted (`৫`→5, `দুই`→2).
- "At least N", "over N" → N and `notes: LOWER_BOUND`. "Dozens", "many", "hundreds" without a number → null and
  `notes: VAGUE_COUNT`.
- `death_count` = people reported dead in the main event (victims of a killing included). Missing or
  presumed-dead are NOT deaths unless the article calls them dead; note `MISSING_N`.
- `injury_count` = injured/wounded/hospitalised-for-injury. `affected_count` = affected, stranded, displaced,
  homeless or marooned persons (merged, PROPOSED; the teacher schema keeps `displaced_count` separate).
- Do not add numbers across different events.

## C. Subtypes and vehicles (extension fields NOT in the v0.1 schema)
The teacher schema has subtypes (`accident`: road, rail, industrial, marine, air, other; `disaster`: flood,
cyclone, earthquake, fire, landslide, storm, tsunami, drought, other; `crime`: murder, rape, robbery, assault,
kidnapping, arrest, drug_bust, theft, other) and vehicle / crop mentions. The v0.1 export has no field for
them. Until the owner decides (see `SCHEMA_RECONCILIATION_v03.md`), annotate as follows:
- vehicles → `VEHICLE` entity spans; crops → `CROP` entity spans; disaster / crime kinds → `DISASTER_TYPE` /
  `CRIME_TYPE` entity spans (these already exist in the 11-type NER ontology);
- the subtype itself goes in `notes` as `SUBTYPE: <value from the lists above>` (free text until a field exists).

## D. Fire / explosion / blaze
Map to `disaster` (subtype fire), as in `GUIDELINES.md` §3. Industrial or vehicle fires with a clear
transport/industrial cause: label `accident` **and** `disaster` only if the article reports both aspects
(PROPOSED); otherwise the dominant framing.

## E. Events outside Bangladesh, historical and syndicated text
Annotate normally (the type and spans do not depend on country); put `NON_BD` in `notes`. Retrospective
pieces and anniversaries of old events → `event_present=false`. If the article text is clearly a syndicated
copy of another article you have already annotated, annotate it again independently and note `SEEN_BEFORE`.

## F. Disagreement-prone cases to flag (pilot only)
Write `GUIDE?: <short reason>` in `notes` whenever a rule above or in `GUIDELINES.md` did not decide the case.
These notes drive the guideline revision between pilot and test annotation.

## G. Wellbeing and sensitive content
Articles can describe killings, sexual violence, child victims and disasters with many deaths. Take breaks;
you may skip any article and mark `notes: SKIPPED_DISTRESS` (the article is then re-assigned; skipping is never
held against you). Do not copy article text outside the annotation tool.
