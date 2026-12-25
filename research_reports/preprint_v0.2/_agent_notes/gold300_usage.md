# Gold-300 tooling — usage note

Status: tooling only; **no annotations, gold labels or real-data results exist**. Tests use
synthetic fixtures only. Silver/LLM/rule labels are never gold.

## Commands (repo root)
```bash
# 1. sample (pool files: .parquet/.jsonl/.csv/.json; need article_id, body, candidate_stratum)
python -m ml.evaluation.gold300 sample --accepted acc.parquet --rejected rej.parquet \
    --out g300/ --seed 20260101 [--quotas quotas.json]
#   -> g300/selection_PRIVATE.jsonl, g300/manifest.json  (sha256 of inputs, seed, versions, shortfalls)

# 2. export (blinded) + private key written OUTSIDE the export dir
python -m ml.evaluation.gold300 export --selection g300/selection_PRIVATE.jsonl --split pilot \
    --out g300_pub/pilot --key-out private/key_pilot.json --seed 20260101
python -m ml.evaluation.gold300 export ... --split test ...

# 3. validate / 4. agreement / 5. adjudicate / 6. evaluate
python -m ml.evaluation.gold300 validate  --annotations a01.jsonl --export g300_pub/test/annotator_test.jsonl
python -m ml.evaluation.gold300 agreement --a a01.jsonl --b a02.jsonl --bootstrap 1000 --report agr.json
python -m ml.evaluation.gold300 adjudicate queue --a a01.jsonl --b a02.jsonl --export <export.jsonl> --out queue.jsonl
python -m ml.evaluation.gold300 adjudicate merge --a ... --b ... --export ... --decisions adj.jsonl --out gold.jsonl
python -m ml.evaluation.gold300 evaluate --gold gold.jsonl --predictions preds.jsonl --key private/key_test.json --report eval.json
```

## Formats
- Pool row: `article_id, title?, body, language?, candidate_stratum` in {accident, disaster, crime, crop_report, non_target}; optional `incident_id`/`cluster_id` (reused for grouping); silver columns (e.g. `silver_label`, `confidence`) are copied to the PRIVATE key only. Pool = which file (`--accepted` = passed prefilter, `--rejected` = failed).
- Quotas default: 5 pilot + 25 test per (stratum x pool) cell = 50 + 250. Missing cells are reported as shortfalls, never refilled.
- Annotator export / annotation records / gold: see `ml/evaluation/gold300/ANNOTATION_SCHEMA.md`. Annotator files: one JSON line per (article, annotator) with `annotator_id`. Gold rows have `label_provenance="human_gold"`, `annotator_ids`, `adjudicated`, `adjudicator_id`, `disagreement_fields`.
- Predictions: `article_id, event_types[], evidence_spans[{start,end,event_type?}], location?, counts?` — offsets into the exported body.
- Guidelines draft: `ml/evaluation/gold300/GUIDELINES.md` (PROPOSED rules marked).

## Assumptions the owner must confirm
1. `candidate_stratum` and the rule-accepted/rejected split come from you; a rule-REJECTED article with a target stratum needs a stratum from some other (silver/LLM) source — expect shortfalls there.
2. Thresholds (PROPOSED): near-dup Jaccard >= 0.8 on word 3-shingles (dropped); same-incident grouping >= 0.4 (or equal `incident_id`/`cluster_id`); one article per incident group per split.
3. Headline subset excludes gold crop_report-only articles; crop_report scored separately everywhere.
4. Span agreement/eval match offsets irrespective of type label; counts limited to death/injury/affected.
5. Opaque article ids use salt `gold300` by default — change `--salt` per release.

## Known limitations
- Near-dup/grouping runs on a per-cell capped subsample (20x quota) and ignores shingles in >50 articles; incidents outside the subsample are not detected. Pure Python, fine for ~10^4 candidates.
- Label Studio config/tasks are generated, but there is no LS-result → annotation converter yet; LS offsets are UTF-16 units (differ from Python code points only for non-BMP chars; validator warns). The JSONL/CSV route is the supported one.
- Agreement is two-annotator only; Krippendorff alpha is nominal on article-level binary labels.
- Bootstrap resamples articles, not incident groups.
- Not tested on real data or at 685k-row scale.

## Annotator effort (ESTIMATE, not measured)
Assuming ~5–8 min/article for full annotation (types, evidence, counts, entities, relations) and ~2 annotators: pilot 50 ≈ 4–7 h each; test 250 ≈ 21–33 h each; adjudication of ~25–40% disagreements (~60–100 articles) ≈ 6–12 h; guideline revision ≈ 4–8 h. Total ≈ 60–100 person-hours. Measure on the pilot and revise.
