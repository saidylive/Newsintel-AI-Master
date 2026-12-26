# Bengali news NER — annotation guidelines (DRAFT v0.1)

**Status.** Every rule marked **[PROPOSED]** was written by the tooling author, not taken from the owner's academic guidelines (which are not in the repository). They must be approved or replaced before annotators start (see `../GOLD300_DECISIONS_FOR_APPROVAL.md`, DEC-13, DEC-33, DEC-34). Unmarked rules follow the repository's NER ontology (`ml/models/named_entity_recognition/schema.py`) and tokenizer (`ml/preprocessing/prepare_ner_dataset.py`).

**All Bengali examples below are SYNTHETIC / linguistic illustrations that the author composed; none is taken from the corpus.** They are not annotations of any real sentence.

## 1. What you do
You receive sentences already split into tokens (one token per line in the CoNLL-style file, or `tokens` in JSONL). You fill the **tag** for every token with one of 23 BIO labels: `O`, and `B-X` / `I-X` for the 11 types `PERSON ORG LOCATION DATE NUMBER QUANTITY VEHICLE CROP DISASTER_TYPE CRIME_TYPE FACILITY`. Never change, add, merge or split tokens. You see no model output, no dictionary hits, no pre-filled tags: the tag column is empty. Do **not** use an LLM, a NER tool or the project dictionaries to pre-fill tags; the file's `label_provenance` value `human_gold` asserts that every tag was set by you by hand. Set `annotator_id` to your assigned short id (e.g. `a01`).

BIO: the first token of a mention is `B-X`, further tokens of the same mention `I-X`, everything else `O`. `I-X` may only follow `B-X`/`I-X` of the same type. Two adjacent mentions of the same type start with a new `B-X`.

## 2. Tokens in this data
Tokens come from the repository tokenizer: runs of Bengali-block characters, runs of Latin letters, runs of ASCII digits, and every other single character (`-`, `,`, `.`, `(`, `)`, `।` …) as its own token. Consequences:
* an inflected word is **one** token (`ঢাকায়`, `ট্রাকের`, `৩৫টি`): you tag the whole token;
* `ঢাকা-চট্টগ্রাম` is three tokens `ঢাকা` `-` `চট্টগ্রাম`; `মো.` is two tokens `মো` `.`; `(৩৫)` is three tokens;
* Bengali digits are Bengali-block characters, so `৩৫` and `৩৫টি` are single tokens, while ASCII `35` is a digit token.

## 3. Core rules
1. **Tag what the sentence says, not what a dictionary would match.** A word is an entity only if in this sentence it is used as one. Words that merely start with a dictionary word are not entities of that type (examples in §5).
2. **Inflected tokens (suffix handling).** Case/possessive/plural suffixes (`-য়`, `-তে`, `-ে`, `-র`, `-ের`, `-কে`, `-রা`, `-গুলো`, classifier `-টি`/`-জন` …) stay on the token; the whole token gets the entity tag. `সাভারে` → `B-LOCATION`; `ট্রাকের` → `B-VEHICLE`; `বন্যায়` → `B-DISASTER_TYPE`. In a multi-token mention only the last token carries the suffix and every token is tagged as part of the mention.
3. **Longest natural mention, flat spans.** One tag per token; **no nesting**. Choose the outermost named/typed unit (§4). **[PROPOSED]**
4. **Titles, honorifics, roles are not part of PERSON** (`প্রতিমন্ত্রী`, `ওসি`, `ডা.`) unless they are part of the name as written. **[PROPOSED; same as Gold-300 v0.1 GUIDELINES §6]**
5. **Pronouns, generic nouns and anaphora are never entities** (`তিনি`, `ছেলে`, `চালক`, `শিশুটি`, `পুলিশ সদস্য`). **[PROPOSED]**
6. **Ambiguity.** If after reading the guideline you still cannot decide, choose the most plausible reading, and write `GUIDE?: <short reason>` in `notes`. Do not leave tags empty. If a sentence is unusable (garbled, truncated mid-word, not Bengali news text), set `notes` to `EXCLUDE: <reason>` and leave all tags empty — it is then dropped or adjudicated. **[PROPOSED]**
7. **Your own word is final for your file.** Do not discuss sentences with the other annotator before both files are submitted; disagreements are resolved later by a third adjudicator.
8. Annotate only what the sentence states; do not look up persons or places. If distressing content makes you want to stop, use `EXCLUDE: SKIPPED_DISTRESS`; this is never held against you.

## 4. The 11 types
| type | tag | what | **[PROPOSED]** boundaries |
|---|---|---|---|
| PERSON | named individuals | `শেখ হাসিনা` / `শেখ হাসিনার` → `B-PERSON I-PERSON`. Name abbreviations: `মো` `.` `আব্দুল` `করিম` → whole span `B-PERSON I-PERSON I-PERSON I-PERSON` (the `.` token is inside the span). Victim/suspect names count. Nicknames count (`আলু মিয়া`). Groups (`ছাত্রলীগের নেতা`) do not. |
| ORG | named organisations & well-known institutions | `আওয়ামী লীগ`, `বাংলাদেশ ব্যাংক`, `প্রাণ গ্রুপ`, `পুলিশ`, `র‍্যাব`, `ফায়ার সার্ভিস`. Unnamed generic bodies (`একটি কোম্পানি`, `স্থানীয় লোকজন`) → `O`. A place inside an organisation name is part of the ORG (no nested LOCATION). |
| LOCATION | geopolitical / geographic places | country, division, district, upazila, union, village, city, area, river, locality: `ঢাকা`, `কুমিল্লার`, `সাভারে`, `পদ্মা` → single tokens. A place inherited from a facility name is part of the FACILITY. |
| FACILITY | built or named infrastructure | hospitals, bridges, roads/highways, markets, stations, schools, factories, bus stands: `ঢাকা মেডিকেল কলেজ হাসপাতাল`, `মহাসড়ক` when part of a named road: `ঢাকা` `-` `চট্টগ্রাম` `মহাসড়কে` → `B-FACILITY I-FACILITY I-FACILITY I-FACILITY` (hyphen inside the span; owner to confirm, §7 DEC-33). Bare generic `হাসপাতালে`, `সড়কে` → `O`. |
| DATE | dates and date expressions | `২৫ মার্চ ২০২৪` → `B-DATE I-DATE I-DATE`; `২০২৪ সালে` → `B-DATE I-DATE`; weekday/relative: `গত বুধবার` → `B-DATE I-DATE`, `বুধবার` → `B-DATE`. Clock times and parts of day (`রাত ৮টায়`, `সকালে`) → `O` unless inside a date expression. |
| NUMBER | bare numerals and number words, including counts of people/things with a classifier | `৩`, `তিন`, `তিনজন`, `৩৫টি`, `দুই`; also ages written as a bare number: `(৩৫)` → `(` `B-NUMBER` `)`. |
| QUANTITY | a number **plus a separate unit/measure/currency token** | `২ লাখ টাকা`, `৫০ হেক্টর`, `৩৫ বছর`, `৫০ শতাংশ`, `১০ মণ` → `B-QUANTITY I-QUANTITY …`. If the unit is attached (`৫০হেক্টর`) it is a single token; tag `B-QUANTITY`. |
| VEHICLE | vehicle types | `বাস`, `ট্রাকের`, `মোটরসাইকেল`, `প্রাইভেটকার`, `পিকআপ` `ভ্যান` (`B-VEHICLE I-VEHICLE`); drop adjectives (`যাত্রীবাহী`). Brand/model only when it is the vehicle noun. |
| CROP | crops | `ধানের`, `আলু`, `পাট`; with season word as one mention: `বোরো` `ধান` → `B-CROP I-CROP`. |
| DISASTER_TYPE | natural-disaster / fire / accident kinds as event nouns | `বন্যায়`, `ঘূর্ণিঝড়`, `অগ্নিকাণ্ডে`, `ভূমিকম্প`, `নদীভাঙন`. Named cyclones (`ঘূর্ণিঝড় আম্ফান`) → whole span DISASTER_TYPE. |
| CRIME_TYPE | crime kinds as event nouns | `হত্যা`, `ডাকাতি`, `ধর্ষণ`, `চুরি`, `প্রতারণা`; in `হত্যা মামলা` only `হত্যা` is tagged, `মামলা` stays `O`. |

## 5. Dictionary-trap and ambiguity examples (SYNTHETIC illustrations)
The pre-existing weak dictionaries use prefix matching with a ≤3-character suffix, so they mis-tag words like these. You must not follow them:
| token | read as | tag |
|---|---|---|
| `ধানমন্ডিতে` (in Dhanmondi) | place, not `ধান` | `B-LOCATION` |
| `পাটগ্রামে` (in Patgram upazila) | place, not `পাট` | `B-LOCATION` |
| `বাসস্ট্যান্ডে` (at the bus stand) | infrastructure, not `বাস` | `B-FACILITY` |
| `আলুর` in `আলুর দাম` (potato price) | crop | `B-CROP` |
| `আলু` `মিয়া` (a man nicknamed Alu) | person | `B-PERSON I-PERSON` |
| `আগুনে` in a report of a fire incident **[PROPOSED]** | event noun | `B-DISASTER_TYPE`; metaphorical use → `O` |

**Worked synthetic sentence 1.** Tokens → tags
`ঢাকায়`→B-LOCATION · `বাস`→B-VEHICLE · `উল্টে`→O · `তিনজন`→B-NUMBER · `নিহত`→O · `হয়েছেন`→O · `।`→O

**Worked synthetic sentence 2 (multi-token, abbreviation, date).**
`গত`→B-DATE · `বুধবার`→I-DATE · `মো`→B-PERSON · `.`→I-PERSON · `আব্দুল`→I-PERSON · `করিম`→I-PERSON · `ঢাকা`→B-FACILITY · `-`→I-FACILITY · `চট্টগ্রাম`→I-FACILITY · `মহাসড়কে`→I-FACILITY · `ট্রাকের`→B-VEHICLE · `ধাক্কায়`→O · `মারা`→O · `যান`→O · `।`→O

**Worked synthetic sentence 3 (quantity vs number).**
`২`→B-QUANTITY · `লাখ`→I-QUANTITY · `টাকা`→I-QUANTITY · `ক্ষতি`→O · `হয়েছে`→O · `;`→O · `৩৫টি`→B-NUMBER · `ঘর`→O · `পুড়ে`→O · `গেছে`→O

(Example sentences are shown token-by-token for the rule only; they are not part of the sampled subset and carry no evidential value.)

## 6. Nested, overlapping and contested cases (all **[PROPOSED]**)
* **No nesting.** `বাংলাদেশ ব্যাংক` → ORG (not LOCATION+ORG); `ঢাকা মেডিকেল কলেজ হাসপাতাল` → FACILITY.
* **Conjunctions.** `ঢাকা ও চট্টগ্রামে` → `B-LOCATION O B-LOCATION` (two mentions, `ও` is `O`). Lists with commas likewise.
* **Appositives.** `ঢাকা বিভাগের মানিকগঞ্জ জেলায়` → each place separately; `বিভাগের`, `জেলায়` are `O`. Whether `জেলা`/`উপজেলা` words belong to the place name is an owner decision (DEC-33); default: not part of the name unless the sentence writes it as the name (`সিটি করপোরেশন` → `O`).
* **Type conflicts:** a place-named institution (`ঢাকা বিশ্ববিদ্যালয়`) → ORG if the sentence speaks of people/decisions (`বিশ্ববিদ্যালয় কর্তৃপক্ষ`), FACILITY if it speaks of a location/building; if unsure, ORG with a `GUIDE?` note.
* **Cross-lingual tokens** (Latin words inside Bengali sentences, e.g. `TK`, `BNP`): tag by the same rules; abbreviations of organisations → ORG.
* **Event words that are also crimes/disasters in compounds** (`অগ্নিকাণ্ডের ঘটনায়`): tag only the event noun.

## 7. Workflow, agreement and what is NOT claimed
Two annotators work independently (opaque sentence ids, shuffled order); `validate` each file; `agreement` (entity-level exact F1 and token Cohen's κ, before adjudication); a **third** person adjudicates disagreements; `finalize` writes the gold file with `label_provenance: human_gold` and ≥2 annotator ids; only that file may be scored with `evaluate`. Agreement gate values are not yet fixed (owner decision). The sampled subset is stratified (source × weak-dictionary presence), **not** a representative sample of the corpus; gold results must be reported per stratum with confidence intervals and must not be read as a corpus-wide NER accuracy. The subset is a sentence-level resource; no context is shown (owner may decide to show the article, DEC-31).
