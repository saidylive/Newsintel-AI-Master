# 10 - Evaluator human-review guidelines

All examples below are **SYNTHETIC** (invented for this document; no real article text). Real review files live in the private workspace.

## 1. Your task
Each row shows a **predicted value** (produced by the NewsIntel extraction pipeline) and a **reference value** (a silver label produced by an LLM teacher - *not* ground truth), plus the article title, the first ~1,200 characters of the article, a snippet around the prediction and the reference's own evidence spans. You judge **what the article says**. You are *not* told, and must not guess, how any automatic scorer treated the row.

For every row fill `judgment` with exactly one code:

| code | name | use it when |
|---|---|---|
| `CSM` | correct semantic match | predicted and reference value express the same information about the same event, and both are consistent with the article (or the article is consistent with the shared value) |
| `IM` | incorrect match | the two values are different information (different number, place, category, vehicle, relation) - and you cannot say that only one of them is wrong, or both are plausible readings of different things |
| `AI` | ambiguous / insufficient information | the article excerpt does not let you decide, the value could be read two ways, or the excerpt is cut before the relevant sentence. Use sparingly and say why in `notes` |
| `IRL` | incorrect reference label | the **reference (silver) value is wrong or unsupported by the article**, and the prediction is right or no prediction exists. Also: a prediction that is supported by the text but the reference simply lacks it |
| `IMP` | incorrect model prediction | the **prediction is wrong or unsupported**, or the model produced nothing although the reference is right (missed value) |
| `IEA` | incorrect event alignment | (event rows only) the predicted event and the reference event are not the same real-world event (e.g. the prediction describes the fire but was paired with the robbery) |

Optional `secondary_judgment`: a short tag (`GRANULARITY_COARSER`, `GRANULARITY_FINER`, `TRANSLITERATION`, `UNIT_CONVERSION`, `BOTH_WRONG_SAME_WAY`, `OTHER`). `confidence_1to3`: 1 = unsure, 3 = certain. `notes`: free text, no copying of long article passages.

**Decision order.** (1) Read the context. (2) Decide what the article supports for this field. (3) Compare: same information -> `CSM`. (4) If not the same: who is wrong? only the reference -> `IRL`; only the prediction -> `IMP`; neither can be shown wrong but they differ / both wrong -> `IM`; cannot tell -> `AI`.
For `missing_reference` rows (a prediction with no reference value) only `IRL` (prediction is right, reference lacks it), `IMP` (prediction unsupported) or `AI` apply. For `missing_prediction` rows (a reference with no prediction) only `IRL` (reference unsupported), `IMP` (reference right, the model missed it) or `AI` apply.

## 2. Worked SYNTHETIC examples - one per judgment class

**CSM - correct semantic match.** Field `death_count`. Context: "Three people were killed and five injured when a bus collided with a truck." Predicted `three`, reference `3`. -> `CSM` (number word = digit).
Field `location`, predicted `ঢাকা`, reference `Dhaka`, article says "in Dhaka". -> `CSM` (same place in two scripts).

**IM - incorrect match.** Field `vehicles_involved`. Context: "A bus hit a rickshaw near the bridge." Predicted `rickshaw`, reference `bus`. Both values are supported by the article but they are *different* values (different members of the list), so they are not the same information and neither side is wrong -> `IM` (note: "both supported, different list members"). Use `IM` only when you cannot name one side as wrong; **prefer `IMP` / `IRL` whenever you can.**

**AI - ambiguous or insufficient information.** Field `injury_count`. The 1,200-character excerpt ends in the middle of the sentence "At least four people were injur-". Predicted `4`, reference `5`. -> `AI` (note: "excerpt truncated").

**IRL - incorrect reference label.** Field `crime_subtype`. Context: "the man was beaten to death by a group of attackers." Predicted `murder`, reference `assault`. The article supports murder. -> `IRL`.

**IMP - incorrect model prediction.** Field `vehicles_involved`. Context: "A bus hit a rickshaw near the bridge." Predicted `truck`, reference `bus`. The article has no truck -> `IMP`. Field `death_count`. Context: "Ten bodies were recovered; nine passengers had been identified." Predicted `9`, reference `10`: the death count is ten, the prediction took the identified-passengers number -> `IMP` (9 and 10 are different counts; closeness is irrelevant).

**IEA - incorrect event alignment.** Event row. Article: "A fire killed two people in the port city. Separately, a robbery took place at a shop in the capital." Predicted event `type=disaster | location=port city | death_count=2`; reference (aligned) `type=crime | location=capital | crime_subtype=robbery`; other reference events: `type=disaster | location=port city | death_count=2`. -> `IEA` (prediction matches a *different* reference event of the same article). If the predicted event is the same incident as the aligned reference -> `CSM`.

## 3. Locations (Bangla <-> English)
* Same place under different spelling or script is `CSM`: `কুষ্টিয়ায়` (locative suffix) = `Kushtia`; `Barishal` = `Barisal`; `Cumilla` = `Comilla`. Inflectional suffixes (-য়, -ে, -র, -তে) are not part of the name.
* Judge the place the article gives *for this event*. A prediction that names a different place mentioned in the article (e.g. the capital where a minister spoke) while the event happened elsewhere is wrong: `IMP`.
* A homonym is **not** the same place unless the article makes it so: `Kalia` (Narail) vs `Kalia` (another district). Use the article context; if it cannot be resolved -> `AI`.
* A road, bridge or highway spanning districts ("Dhaka-Chittagong highway") is matched by either end only if the article places the event there.
* Division / district / upazila / village levels, see 5.3.

## 4. Numbers, units, counts
* Bengali digits (`৩`) = ASCII digits (`3`). Number words (`তিন`, `three`), `lakh` = 100,000, `crore` = 10,000,000 are equal to their numerals: `২ লাখ` = `200,000`.
* Counts must agree **exactly**: `9` vs `10` is different information even though they are close. Relative tolerance is never assumed by a human reviewer: if the article itself says "about 100" and the two values are `100` and `105`, mark `AI`/`IM` by your judgment of the article, not by closeness.
* "No death" is `0`; an absent count is *unknown*. A predicted `0` against a missing reference is not the same information as a missing value (it is a claim).
* Units: `maund`, `ton`, `hectare` differ; convert before comparing only when the article gives the unit (1 maund ~ 37.3 kg). Per-hectare rates are not totals.
* Ages, dates, money amounts are not counts: `17-year-old` is not 17 deaths -> `IMP` if predicted as a count.

## 5. Categories, relations and granularity
5.1 **Categorical values** (crime type, disaster type, crop, vehicle): synonyms across languages are `CSM` (`হত্যা` = `murder`; `ট্রাক` = `truck`). A broader value that contains the narrower one is **not automatically** a match: `rice` vs `Boro rice` - `CSM` only if the article does not distinguish the season (tag `GRANULARITY_COARSER`), otherwise `IM`.
5.2 **Relations** (`head -[RELATION]-> tail`): judge the *tail* value for the relation named in `field` (`relation:OCCURRED_IN` -> place of the event, `relation:HAS_DEATH_COUNT` -> the death count). **Direction matters**: `Sylhet -[OCCURRED_IN]-> flood` (place as head, event as tail) is the inverse of "flood occurred in Sylhet" and is wrong. A predicted relation that is true but absent from the reference is `IRL` (reference incomplete); an unsupported relation is `IMP`.
5.3 **Granularity.** When one value is the district and the other an upazila/area inside it and the article supports both (the event is in that upazila, which is in that district), the pair describes the same location at different levels: judge `CSM` and tag `GRANULARITY_COARSER` (prediction coarser) or `GRANULARITY_FINER`. If the two places are different units that merely share a district (the prediction names the district where the minister spoke, the event was in another upazila) -> `IM`/`IMP`. Division (`Dhaka Division`) vs district (`Dhaka`) are different levels: `CSM` + tag only if the article means the same area.

## 6. Silver vs gold - keep them apart
The reference is an **LLM label**. Do not defer to it. If the article contradicts the reference, say so (`IRL`), even if the prediction agrees with the reference's wrong value (then the pair is a match of two wrong values: judge `CSM`, secondary tag `BOTH_WRONG_SAME_WAY`).

## 7. Practicalities
* Do not look at any scorer output, do not run the pipeline, do not use a translation or LLM tool to decide; a dictionary / map is fine.
* Work alone and independently from the other reviewer; do not discuss before both files are frozen.
* One row per judgment; leave a row blank only if it is genuinely impossible to open the context (then write `AI` and say why).
* Expect ~2-3 minutes per row; take breaks - fatigue lowers agreement.
* Save as UTF-8 CSV with the same columns; name the file `reviewer_<letter>.csv`.
