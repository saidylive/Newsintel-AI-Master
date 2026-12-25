# Gold-300 annotation guidelines — DRAFT v0.1

Status: **DRAFT, untested with annotators.** Rules marked **PROPOSED** are invented
here, not taken from the repo; they need owner sign-off and a pilot (50 articles)
before the 250 test articles are annotated. Offsets and field formats: `ANNOTATION_SCHEMA.md`.

## Sources of the rules
| Rule area | Derived from |
|---|---|
| Four target types accident/disaster/crime/crop_report; "none" = no event | `newsintel_staging/schemas/pass1.py` (`Pass1EventType`, `no_event`) |
| What a type covers; subtypes; count fields (death/injury/affected/missing/displaced, victim/suspect/arrested) | `newsintel_staging/schemas/events.py`, `docs/backend/extraction-schema.md` |
| Older taxonomy wording (road_accident, crime, fire_disaster, unknown) | `docs/backend/event-taxonomy.md` — superseded by the four-type set above; fire/explosion/blaze → **disaster** (PROPOSED mapping, taxonomy lists `fire_disaster`) |
| Entity types (11) and relation labels (19) | `ml/models/named_entity_recognition/schema.py`, `ml/models/relation_extraction/schema.py` |
| Evidence = verbatim sentence supporting the label | `Pass1Event.evidence_text` (`pass1.py`), `ml/models/evidence_selection/schema.py` |
| Prefilter keyword families (what the rules "see") — annotators are NOT told which articles passed | `newsintel_staging/pipeline/prefilter.py` |

## 1. Unit and blindness
Annotate each article independently from title+body. You do not know, and must not
try to infer, which articles were rule-selected or what any system predicted. Do not
consult other annotators before submitting.

## 2. Event present?
`event_present = true` iff the article **reports a concrete, specific occurrence**
(it happened, or is happening) of at least one target type. `false` for: opinion,
policy, statistics roundups without a specific occurrence, sports/political "injuries",
court procedure about an old case with no new event, forecasts/warnings of events that
have not occurred (PROPOSED: forecasts → false), historical retrospectives.
Edge cases (PROPOSED): a follow-up article (arrest after an earlier robbery) is an event of
type `crime` if the arrest/charge is the news; a protest clash with deaths → `crime` only if
the article frames killing/assault as a crime, else mark `notes`.

## 3. Event types (multi-label)
- `accident`: road, rail, water or other transport/industrial accidents with casualties or damage.
- `disaster`: flood, cyclone, earthquake, landslide, lightning, storm, **fire/explosion/blaze** (PROPOSED mapping), drought.
- `crime`: murder, rape, robbery, kidnapping, arrest/charge/sentencing for a specific offence, drug seizure, police raids.
- `crop_report` (**extension track**): crop area, yield, production, season, crop damage/harvest reports. The current classifier does not support it; it is annotated and scored separately.
Multiple labels are allowed when the article reports distinct events or one event with two aspects (flood + crop damage → `disaster` and `crop_report`). Do not add a label without an evidence span.

## 4. Evidence spans
One or more spans per assigned type: the shortest contiguous text (normally one
sentence or clause, **in `body` only**) that by itself supports the label. Select
sentence boundaries including the terminal punctuation (। . ? !) (PROPOSED convention, keeps exact-match agreement attainable). Never trim in the middle of a Bengali conjunct or between a base character and its vowel sign / nukta / virama / ZWJ/ZWNJ; the validator warns on such boundaries.

## 5. Location, date, counts
- `location`: most specific place of the event, **copied verbatim** from the text (e.g. upazila/district/road). If several, the event site, not the reporting dateline. null if absent.
- `event_date`: ISO `YYYY-MM-DD` of the event itself. Resolve relative dates ("Tuesday") only if the article date is in the text (PROPOSED: otherwise null). Do not use publication date as a default.
- `counts` (`death_count`, `injury_count`, `affected_count`): integers stated in the article for the main event, Bengali digits and words converted (৫ → 5, "দুই" → 2; লাখ=100,000, কোটি=10,000,000). null = not reported; 0 only when the article explicitly states none. Ranges/estimates ("at least 3") → the stated number, add `notes`. Totals across several events: use the main event's number. `affected_count` also covers displaced/stranded (PROPOSED merge; repo has separate displaced_count). `missing_count`, `victim_count`, `arrested_count` exist in the teacher schema but are **not** annotated in Gold-300 v0.1 (PROPOSED scope cut).

## 6. Entities and relations
Annotate mentions in `body` with the 11 repo types (PERSON, ORG, LOCATION, DATE, NUMBER, QUANTITY, VEHICLE, CROP, DISASTER_TYPE, CRIME_TYPE, FACILITY); longest natural mention, no leading titles/honorifics unless part of the name (PROPOSED). Relations between annotated entities using the repo relation labels (OCCURRED_IN, HAS_DEATH_COUNT, …); `NO_RELATION` is implicit and must not be annotated. Only annotate relations stated or directly implied in one sentence (PROPOSED).

## 7. Text hygiene
Work on the exported body as-is (NFC, never re-normalised). Mixed Bengali/English text is
kept verbatim. Report encoding problems in `notes`.

## 8. Process (PROPOSED)
Pilot 50: two annotators label all 50, discuss and refine this document, **pilot articles are then excluded from reported test metrics**. Test 250: two independent annotators per article, disagreements to a third adjudicator (`adjudicate queue/merge`). Report kappa/alpha before adjudication.
