import json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]
CBC = "confirmed_by_code"; ND = "needs_data"
def chk(status, summary, evidence, basis, *extra):
    d = {"status": status, "summary": summary, "evidence": evidence, "basis": basis}
    for x in extra:
        if x.startswith(("audit_leakage", "adapt audit", "(manual)")): d["tool"] = x
        elif x.startswith((CBC, ND)) or x in ("documented",): d["evidence_status"] = x
        else: d["data_needed"] = x
    return d
rep = {
 "schema_version": 1,
 "kind": "leakage_audit_static_phase",
 "git_commit": "a34edb49dbd99d6f91d325ebfeccdb3842ba87f3",
 "audit_date_utc": "2026-12-25",
 "data_available_in_checkout": False,
 "leakage_free_claim": False,
 "statement": "NO leakage-free claim is made. Data-dependent checks were NOT_RUN (no corpus in checkout); the static phase found confirmed structural risks that make leakage-free evaluation unattainable for the relevance and event-type headline numbers as currently computed.",
 "status_legend": {"PASS": "check ran on data and found nothing", "FAIL": "check ran and found leakage",
                   "STRUCTURAL_RISK": "the code path guarantees leakage is possible/likely; magnitude needs data",
                   "NOT_RUN": "needs data not present in the checkout", "NOT_APPLICABLE": "by construction"},
 "tool": {"module": "ml/evaluation/audit_leakage.py", "tests": "tests/test_audit_leakage.py (synthetic fixtures only)",
          "run_commands": ["python -m ml.evaluation.audit_leakage --task relevance --out reports/leak_relevance.json",
                           "python -m ml.evaluation.audit_leakage --task event_type --cluster-col incident_id --source-col source --out reports/leak_event_type.json",
                           "python -m ml.evaluation.audit_leakage --task evidence --target-col target --out reports/leak_evidence.json"]},
 "checks": {
  "train_val_test_exact_duplicates": chk("NOT_RUN","exact duplicate text across splits","no dataset parquet in checkout","Upstream only exact body_hash dedup (386 removed of 713,239) so exact dups were removed at corpus level, but the relevance random negatives and cross-source copies were not re-checked","audit_leakage.exact_duplicates","task{1,2,3} parquets"),
  "near_duplicate_syndicated": chk("STRUCTURAL_RISK","near-duplicate / syndicated articles across splits","clean.py:166-168 dedups on exact body hash only; no near-dup step exists (semantic dedup is PLANNED in CLAUDE.md)","Kaggle sources include multiple outlets that republish wire copy; row-level splits (relevance, event type) and article-id-grouped splits (evidence) do not prevent near-copies straddling splits",CBC+"(mechanism); "+ND+"(prevalence)","audit_leakage.near_duplicates (5-word shingles, Jaccard>=0.8)","task parquets"),
  "article_id_overlap": chk("NOT_RUN","same article_id in two splits","relevance dataset has NO article_id column (eval_bundles.py:88-92); event-type splits are row-level (eval_bundles.py:115); evidence uses GroupShuffleSplit(article_id) which prevents overlap by construction","evidence: PASS by construction (GroupShuffleSplit), unverified on data; relevance/event-type: cannot be checked, no id (relevance) / row-level split (event type)","audit_leakage.id_overlap"),
  "event_incident_cluster_overlap": chk("STRUCTURAL_RISK","several articles of one incident in train and test","cluster key (event_type, subtype, geo_id, date) at cluster.py:151 is never used by any split; incidents have 467 multi-member clusters among 8,351 (13_promotion/11_clustering output)","at least 467 incidents have >=2 member articles that can be split across partitions",CBC+"; "+ND,"audit_leakage.cluster_overlap","incident_id->article_id map from stage 11/13"),
  "source_outlet_leakage": chk("STRUCTURAL_RISK","outlet/style cues shared across splits; no held-out-source test","no split stratifies or holds out by source; 6 distinct publishers in the promotion payload","in-distribution only; no cross-source generalisation can be claimed",CBC+"; "+ND,"audit_leakage (source-col)","canonical source column"),
  "annotation_prompt_example_overlap": chk("PASS_BY_CONSTRUCTION","few-shot examples in the teacher prompts that also appear in evaluation data","all six prompt modules were read: zero-shot (instructions + JSON schema + short 'e.g.' fragments); no embedded example articles","prompts: pass1.py, accident.py, disaster.py, crop_report.py, crime.py, _pass2_common.py",CBC,"audit_leakage prompt scan (>=30-char lines)"),
  "checkpoint_to_split_manifest_association": chk("NOT_RUN","published bundle -> exact training rows","no split manifest is written by any training script; HF bundles carry model_manifest.json with metrics {} (docs); evidence lineage-A split uses global random state after other random calls (prepare_evidence_dataset.py:528-534) and is not replayable without evidence_{train,valid,test}.jsonl","Two lineages: A (ml/training, 80/10/10 seed 13, threshold on validation) and B (notebook, 80/20 random_state 0). eval_bundles.py (HEAD) loads lineage-A bundle paths but scores on lineage-B splits; unless the bundle was trained on those lineage-B splits, 'held-out' rows may have been trained on",CBC+"(the mismatch of code paths); "+ND+"(which lineage trained each bundle)","(manual) compare bundle config/training log with split recipe"),
  "threshold_optimised_on_test": chk("STRUCTURAL_RISK","decision thresholds chosen on the rows later reported","calibrate_thresholds.py:111,119 (relevance), :132,141 (event type) maximise F1 on the held-out 20% (random_state=0); eval_bundles.py:92,99 and :115,126 report at that threshold on the identical rows. Commit messages show 0.9107 (calibration) vs 0.9074 (report) for the same threshold 0.81: unexplained","reported F1 is optimistically biased; bias magnitude NEEDS_DATA. NOTE: lineage A (train_event_detector.py:254-275, train_event_classifier.py) selects thresholds on the validation split and reports on a separate test split, which is sound if it produced the bundle",CBC,"audit_leakage.threshold_selection","held-out probabilities"),
  "evidence_sentence_duplication_and_conflicts": chk("NOT_RUN","identical sentences in different splits / with conflicting labels","evidence builder creates positives and negatives per (target_type, target) from the same sentences so the same sentence can legitimately carry different labels under different targets (prepare_evidence_dataset.py)","needs the audit's text+target key to separate legitimate multi-target reuse from true conflicts","audit_leakage.evidence_conflicts","task3 parquet"),
  "ner_split_granularity": chk("STRUCTURAL_RISK","sentence rows from the same article/event in train and test","prepare_ner_dataset.py:416-430: random.shuffle over public+silver+weak rows, then 80/10/10; no article/sentence-source grouping; WikiANN rows are re-shuffled across its own splits","NER test F1 0.841 (HISTORICAL_UNVERIFIED) is not a held-out-article estimate",CBC+"(mechanism); "+ND+"(prevalence)","adapt audit_leakage to ner_{train,test}.jsonl","data/generic/processed/ner_*.jsonl"),
  "re_split_granularity": chk("STRUCTURAL_RISK","several entity-pair rows from one sentence in train and test","prepare_re_dataset.py:341-345: row-level shuffle of (sentence, head, tail) rows then 80/10/10; negatives sampled 2:1 from the same sentences","RE macro-F1 0.782 / accuracy 0.939 are likely optimistic; same sentence (and [E1]/[E2]-marked variants) can appear on both sides",CBC+"(mechanism); "+ND+"(prevalence)","adapt audit_leakage to re_{train,test}.jsonl","data/generic/processed/re_*.jsonl"),
  "relevance_label_validity": chk("STRUCTURAL_RISK","unverified easy negatives treated as ground truth","colab_build_classifiers cell 10: random corpus articles never sent to the LLM are labelled 0; notebook source N_RANDOM_NEG=20,000 vs logged output 6,000","reported relevance F1 mixes teacher agreement with an assumption; a true event among the easy negatives is a label error",CBC),
  "evaluation_set_composition_blend": chk("STRUCTURAL_RISK","blended evidence metric dominated by easy public rows","evaluation-status.md s3: domain R@1 0.811 vs public 0.96-0.98 vs blended 0.892","use the domain slice only",  "documented"),
 },
 "overall": {"fail": [], "structural_risk": ["near_duplicate_syndicated","event_incident_cluster_overlap","source_outlet_leakage","threshold_optimised_on_test","ner_split_granularity","re_split_granularity","relevance_label_validity","evaluation_set_composition_blend","checkpoint_to_split_manifest_association"],
             "not_run": ["train_val_test_exact_duplicates","article_id_overlap","evidence_sentence_duplication_and_conflicts","checkpoint_to_split_manifest_association"],
             "pass_by_construction": ["annotation_prompt_example_overlap"]},
 "recommended_actions": [
   "Run audit_leakage on the three distill parquets and on ner/re jsonl; keep the JSON output as the final 11_LEAKAGE_AUDIT.json (this file is the static phase).",
   "Re-split relevance/event-type by incident or near-duplicate cluster; select thresholds on a validation slice disjoint from the reported test slice; re-score INT8 bundles.",
   "Re-split NER and RE by article, not by row; regenerate their test metrics.",
   "Write a split manifest (article_id lists + sha256) at training time for every released bundle.",
   "Treat Gold-300 (separate incident groups, chosen after the freeze) as the only leakage-controlled evaluation."
 ]
}
(OUT/"11_LEAKAGE_AUDIT.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
print("wrote 11")
