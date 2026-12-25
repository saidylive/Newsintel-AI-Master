# 13 — Gold-300 readiness

**Status: infrastructure READY and tested on synthetic fixtures only; PLANNED data collection has not started. No human annotation exists. No silver label is, or may be described as, gold.**

Tooling: `ml/evaluation/gold300/` (package + CLI `python -m ml.evaluation.gold300 …`), tests `tests/test_gold300_*.py` (27 tests, synthetic fixtures incl. Bengali with combining characters; re-run independently: part of 76 passing new tests). Usage note: `_agent_notes/gold300_usage.md`. Annotation schema and guidelines draft: `ml/evaluation/gold300/ANNOTATION_SCHEMA.md`, `GUIDELINES.md` (every rule the tool-builder had to invent is marked PROPOSED; derived rules cite `docs/backend/event-taxonomy.md` and `extraction-schema.md`).

## Design implemented

| Requirement | Implementation | Verified by |
|---|---|---|
| 50 pilot + 250 disjoint test articles | per-cell quotas, default 5 pilot + 25 test per (stratum × pool) cell; shortfalls reported, never silently refilled | `test_gold300_sampling` |
| Strata: accident, disaster, crime, crop_report, non-target | `candidate_stratum` column ∈ {accident, disaster, crime, crop_report, non_target} | tests |
| Sample from rule-accepted **and** rule-rejected pools | `--accepted` (passed prefilter) and `--rejected` pool files; pool recorded in the private key only | tests |
| Reproducible sampling | seed + sha256 of input files + library versions in `manifest.json`; same inputs ⇒ identical selection | determinism test |
| Article dedup | exact (normalised hash) and near-duplicate (word 3-shingle Jaccard ≥ 0.8, PROPOSED) | tests |
| Incident grouping | reuse upstream `incident_id`/`cluster_id` when present, else shingle similarity ≥ 0.4 (PROPOSED); ≤ 1 article per group per split; pilot/test disjoint by article **and** group | tests |
| Annotation export | blinded JSONL/CSV + Label-Studio config/tasks; opaque article ids (salt `gold300`); whitelist of exported keys | blinding test asserts no stratum/pool/silver label/group id/original id in any exported file |
| Do not expose rule/model labels to annotators | private key file (strata, pools, silver labels) must be written **outside** the export directory | tests |
| Exact character-offset validation | span text must equal `body[start:end]` with **no** normalisation; NFC-equal-but-different is an error; warnings for combining-mark/ZWJ/ZWNJ/virama boundary cuts, non-NFC bodies, non-BMP characters | tests |
| Completeness checks | schema + required-field + per-annotator report (`validate`) | tests |
| Inter-annotator agreement | Cohen's κ, Krippendorff's α (nominal, from scratch; hand-computed checks: κ 0.5 and 0.4, α 8/15), exact/overlap span F1, count agreement, seeded bootstrap CIs | agreement tests |
| Adjudication workflow | `adjudicate queue` → third-annotator queue; `adjudicate merge` → gold with `annotator_ids`, `adjudicated`, `adjudicator_id`, `disagreement_fields`, `label_provenance="human_gold"` | tests |
| Gold evaluation | `evaluate`: event detection P/R/F1, per-label event-type P/R/F1 (+ macro/micro), evidence-span exact/overlap F1, location accuracy, counts (death/injury/affected); per-stratum, per-language, per-pool breakdowns; bootstrap CIs; explicit denominators; **refuses any file whose `label_provenance != "human_gold"`** | evaluate tests incl. CLI |
| crop_report as a separate extension | headline subset excludes crop_report-only articles; crop_report reported in its own block everywhere (the student classifier has 3 labels) | evaluate tests |

## Assumptions the owner must confirm (from the builder's hand-back)
1. A `candidate_stratum` column and the accepted/rejected pool split must be **supplied by you**; rule-rejected articles with a *target* stratum need a stratum from another (silver) source — expect shortfalls in those cells.
2. Near-dup Jaccard ≥ 0.8 (3-shingles), same-incident grouping ≥ 0.4, one article per group per split are PROPOSED thresholds.
3. Headline subset excludes crop_report-only gold articles; counts are limited to death/injury/affected.
4. Span matching ignores the event-type label.
5. Fire/explosion/blaze map to `disaster` (event-taxonomy lists `fire_disaster`, Pass-1 has four types).
6. Change the id `--salt` per release.

## Known gaps
No Label-Studio-result → annotation converter (JSONL/CSV route is the supported one); near-dup/grouping runs on a per-cell capped subsample (20× quota) so incidents outside it are missed; agreement is two-annotator only and bootstraps articles not incident groups; never run on real data or at 685k scale.

## Annotation-effort estimate (ESTIMATE, not measured)
≈ 5–8 min/article, 2 annotators: pilot ≈ 4–7 h each, test ≈ 21–33 h each, adjudication ≈ 6–12 h, guideline revision ≈ 4–8 h ⇒ **≈ 60–100 person-hours**. Measure on the pilot and revise.

## Protocol to keep the benchmark clean (recommended)
1. Freeze models, thresholds and the e2e evaluator **before** sampling; record commit + bundle hashes in the manifest.
2. Sample from the **full corpus** (not only prefilter survivors) so the prefilter's 89.4% recall can itself be measured on gold.
3. Pilot (50) → revise guidelines → κ/α gate (suggest κ ≥ 0.7 on event presence before annotating the 250; PROPOSED) → annotate test (250) → adjudicate.
4. Only after adjudication, run `evaluate` once per frozen system; report with CIs and per-language rows (Bengali vs English) — with n=250 per-language-per-type cells will be thin: state this.
5. Annotators see text only (no model/rule labels, no pool or stratum names). Pilot articles are never reused in test.
6. Publish annotation guidelines, κ/α, and article **IDs/hashes** (not text) subject to source licences.
