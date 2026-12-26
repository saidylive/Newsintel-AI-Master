# Commands (private paths shown as `$PRIV`; nothing below has been run on real judgments)

```bash
PRIV=<private>/v04/evaluator_review          # reviewer files, mapping, merge outputs
KEY=<private>/evaluator_review/review_key.csv # v0.3 key (unchanged)

# 0. (already done; deterministic split of the SAME 100 cases into two reviewer files; random seeds are stored in the private mapping)
python -m ml.evaluation.build_reviewer_files --cases <private>/evaluator_review/review_cases.csv --out-dir $PRIV

# 1. hand reviewer_A_cases.csv|jsonl to reviewer A and reviewer_B_cases.csv|jsonl to reviewer B (separately).
#    They return completed files, e.g. A_submitted.csv / B_submitted.csv.  Freeze: sha256sum A_submitted.csv B_submitted.csv

# 2. merge (adapter; maps opaque ids -> case_id, writes validate_evaluator's input format)
python -m ml.evaluation.merge_reviewer_files merge --mapping $PRIV/reviewer_id_mapping_PRIVATE.json \
  --reviewer-a A_submitted.csv --reviewer-b B_submitted.csv --out-dir $PRIV/merged --cases <private>/evaluator_review/review_cases.csv

# 3. agreement BEFORE adjudication (status PENDING_ADJUDICATION; metrics withheld by design)
python -m ml.evaluation.validate_evaluator --key $KEY --reviewer-a $PRIV/merged/reviewer_A.csv --reviewer-b $PRIV/merged/reviewer_B.csv \
  --out research_reports/preprint_v0.4/evaluator_review/agreement_before_adjudication.json --bootstrap 1000 --seed 13

# 4. third person fills final_judgment + adjudicator_id in $PRIV/merged/adjudication_queue.csv, then:
python -m ml.evaluation.merge_reviewer_files adjudicate --queue $PRIV/merged/adjudication_queue.csv --merged-dir $PRIV/merged --out $PRIV/merged/adjudicated.csv

# 5. final evaluator validation (HUMAN_VALIDATED only with two reviewers + adjudication)
python -m ml.evaluation.validate_evaluator --key $KEY --reviewer-a $PRIV/merged/reviewer_A.csv --reviewer-b $PRIV/merged/reviewer_B.csv \
  --adjudicated $PRIV/merged/adjudicated.csv --out research_reports/preprint_v0.4/evaluator_review/EVALUATOR_VALIDATION_RESULTS.json --bootstrap 1000 --seed 13

# tests (SYNTHETIC data only)
python -m pytest tests/test_merge_reviewer_files.py -q
```

Exit codes: `merge` / `adjudicate` return 1 and print `REFUSED: ...` on any integrity problem (and `merge_report.json` records it); `validate_evaluator` is unchanged and returns 0 with a `status` field (`AWAITING_HUMAN_VALIDATION`, `PENDING_ADJUDICATION`, `SINGLE_REVIEWER_PROVISIONAL`, `HUMAN_VALIDATED`).
