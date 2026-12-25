# Gold-300 annotation schema (`gold300-0.1`)

One JSON object per (article, annotator). Offsets are **Python code-point indices
into the exported `body`** (0-based, end-exclusive, no normalization after export;
the export is NFC once). Titles are context only: spans must be inside `body`.

| field | type | rule |
|---|---|---|
| `article_id` | str | opaque id from the export |
| `annotator_id` | str | stable human id (`a01`...). Ids that look automated (non-human) are refused |
| `event_present` | bool | true iff the article reports a concrete event of any type in `event_types` options |
| `event_types` | list[str] | subset of `accident`, `disaster`, `crime`, `crop_report`; multi-label; empty iff `event_present` false |
| `location` | str\|null | text copied from the article (most specific place of the event) |
| `event_date` | str\|null | `YYYY-MM-DD`; null if not stated/derivable |
| `counts` | obj | `death_count`, `injury_count`, `affected_count`: int >= 0 or null (null = not reported) |
| `evidence_spans` | list | `{start, end, text, event_type}`; `text == body[start:end]`; `event_type` in the four types |
| `entities` | list | `{start, end, text, type}`; type in ENTITY_TYPES (11, repo NER schema) |
| `relations` | list | `{head, tail, relation}`; head/tail = indices into `entities`; relation in RELATIONS (repo RE schema, excluding NO_RELATION) |
| `notes` | str | free text |

Gold records add `label_provenance="human_gold"`, `annotator_ids`, `adjudicated`,
`adjudicator_id`, `disagreement_fields`. `crop_report` is an extension track and is
scored separately from headline metrics.
