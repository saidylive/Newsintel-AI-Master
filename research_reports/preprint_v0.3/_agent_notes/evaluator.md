# Agent notes - evaluator work (Phase B, v0.3)

New files only (no existing file edited; `e2e_v2.py`, `evaluate_all.py`, `tests/test_e2e_v2.py` untouched).

| file | purpose |
|---|---|
| `ml/evaluation/e2e_protocols.py` | P0/P1/P2/P3 + `P3_v2_compat` + `V2_REPLAY`; shared long schema; rule ids; bootstrap over articles |
| `ml/evaluation/audit_e2e_v2.py` | replays e2e_v2's own greedy matching, bins relaxed-only pairs by rule class, normalization probes |
| `ml/evaluation/evaluator_ablation.py` | individual / cumulative / leave-one-out / per-rule ablation + newly-accepted samples |
| `ml/evaluation/build_review_package.py` | stratified blinded review package (private) + `review_sampling_summary.json` |
| `ml/evaluation/validate_evaluator.py` | human-judgment validation statistics; status `AWAITING_HUMAN_VALIDATION` without judgments |
| `tests/test_e2e_protocols.py`, `tests/test_validate_evaluator.py` | SYNTHETIC tests (50 tests incl. tests/test_e2e_v2.py all green) |

## Commands (R = intake root with predictions + silver; PRIV = private dir, never committed)
```bash
export R=<SCRATCH>/intake2; PRIV=<SCRATCH>/private/evaluator_review
A="--predictions $R/artifacts/generic/sample_extracted_events.jsonl --silver $R/data/staging"; V=research_reports/preprint_v0.3
python -m ml.evaluation.e2e_protocols $A --out $V --bootstrap 1000 --seed 13          # 12_STRICT_RELAXED_EVALUATION.csv  (~40 s)
python -m ml.evaluation.evaluator_ablation $A --out $V --private-dir $PRIV              # ablation_summary.csv + samples     (~3 min)
python -m ml.evaluation.audit_e2e_v2 $A --out $V/_agent_notes/evaluator_audit_real.json --private-dir $PRIV
python -m ml.evaluation.build_review_package $A --articles $R/data/staging/02_cleaned_articles.parquet --private-dir $PRIV --public-dir $V
python -m ml.evaluation.validate_evaluator --out $V/11_EVALUATOR_VALIDATION_RESULTS.json      # AWAITING_HUMAN_VALIDATION
python -m pytest tests/test_e2e_protocols.py tests/test_validate_evaluator.py tests/test_e2e_v2.py -q
```
`--protocols` of `e2e_protocols` accepts any of P0_original, P1_strict_normalized, P2_event_aligned_strict, P3_relaxed, P3_v2_compat, V2_REPLAY.

## Schemas
* `12_STRICT_RELAXED_EVALUATION.csv`: `protocol, metric, scope, value, ci_lo, ci_hi, n, numerator, denominator, notes`. `n` = articles; CI = percentile bootstrap over articles (1,000 draws, seed 13); rows with empty CI have no bootstrap (V2_REPLAY, counts, `relaxed_only_accepts`).
  metrics: `type_accuracy`(P0) / `type_accuracy_incl_unsupported`, `type_{precision,recall,f1}` scope `class:*` (crop_report as `class:crop_report(unsupported)`), `type_macro_f1`, `type_micro_f1`, `event_detection[_typed][_excl_unknown]_{precision,recall,f1}`, `field_match_rate` (scope `headline_fields_micro`|`category:*`), `field_{precision,recall,f1}`/`field_coverage`/`field_missing_rate` (scope `field:*`), `relation_{precision,recall,f1}` (scope `micro`|`relation:*`), `location_{precision,recall,f1}`, `location_preds_per_ref`, `unsupported_prediction_rate`, `unsupported_reference_rate`, `excluded_pred_relations`, `relaxed_only_accepts` (scope `rule:*`), P0: `location_f1_exact|partial`, `relation_f1`, `field_match_rate`.
* Counter keys (per article): `f.<field>.{tp,ref,pred,ref_missing,ref_pred_present}`, `r.<REL>.{tp,ref,pred}`, `ev.*`, `conf.<ref>|<pred>`, `T.<type>.<key>` (by reference category), `rule.<RID>.{all,f.<field>,r.<REL>}`, `nz.<field>.*` (zero/null accounting).
* Case log (private only): `article_id, ref_event, scope, name, status(strict|relaxed|paired_reject|v2_only_accept|unmatched_pred|unmatched_ref|spurious_relation), rule, pred_raw, ref_raw, pred_norm, ref_norm, pred_val, ref_val, pred_loc, ref_loc`.
* Review key (private): `case_id, article_id, stratum, scope, field, item_type, evaluator_decision_P3, rule_id, v2_decision, N_h, n_h, inclusion_prob, pred_norm, ref_norm, seed`.
* Judgment codes: CSM, IM, AI, IRL, IMP, IEA (see 10_*).

## Privacy
Article text appears only in `$PRIV/review_cases.{csv,jsonl}` and raw values in `$PRIV/*PRIVATE*.csv`, `$PRIV/v2_relaxed_only_samples.csv`, `$PRIV/review_key.*`; `$PRIV/hash_salt.txt` keys the opaque ids. Public outputs contain aggregates, opaque hashes, rule ids, canonical vocabulary tokens, numbers and gazetteer labels only (free-text tokens masked as `[free-text]`).
