#!/usr/bin/env python
"""Claim-by-claim evidence matrix: manuscript v0.3 statement -> artifact -> status.
STATUS vocabulary: RECOMPUTED (re-derived from raw files/predictions in this programme), RECORDED (read from a package report; not re-derived),
HISTORICAL (past report, not re-checkable), PROVISIONAL (unvalidated scorer / silver reference), PENDING (needs GPU/humans), UNSUPPORTED (do not state).
"""
import csv, json
from pathlib import Path
V4 = Path(__file__).resolve().parents[1]
R = lambda *a: [x for x in a]
rows = [
# section, claim, value, artifact, status, note
("Abstract/Data","Canonical corpus 713,239 articles, 702,394 bn / 10,845 en","713,239","v0.2/02_DATASET_PROVENANCE.md; 03_DATASET_STATISTICS.csv","RECOMPUTED","parquet counts, v0.2 Drive intake"),
("Data","Cleaned 685,214 rows (685,181 unique ids; 674,574 bn / 10,607 en)","685,214","v0.2/02_DATASET_PROVENANCE.md","RECOMPUTED",""),
("Data","Prefiltered 46,110 rows (46,107 unique ids)","46,110","v0.2/03_DATASET_STATISTICS.csv","RECOMPUTED","46,107 is the unique-id count"),
("Data","Funnel Pass-1 10,938 -> 7,210 -> 9,197 events -> 8,935 -> 8,351 incidents","see table 1","v0.2/01_REPOSITORY_AUDIT.md; 03_DATASET_STATISTICS.csv","RECORDED","one historical snapshot; a later Pass-1 snapshot has 11,240 rows"),
("Data","~758,000 collected articles could not be reconciled and is excluded","n/a","v0.2/20_DRIVE_INTAKE_RECONCILIATION.md","RECOMPUTED","only a '758/758' progress string exists; correct to exclude"),
("Data","38,120 articles typed by a separate student pipeline run","38,120","v0.2/20_DRIVE_INTAKE_RECONCILIATION.md","RECOMPUTED","46,107 -> 39,346 -> 38,120"),
("Data","Prefilter retained 160/179 teacher positives (89.4%), rejected 621/972 negatives (63.9%)","89.4% / 63.9%","v0.2/14_BASELINE_ABLATION_REPORT.md","RECORDED","teacher-labelled sample, not human"),
("Data","3,954 of 11,240 Pass-1 records (35.2%) lack a logged successful teacher call","3,954","v0.2/04_SILVER_LABELING_PROTOCOL.md; 17_MISSING_EVIDENCE_REGISTER.md","RECOMPUTED","origin of those labels is MISSING"),
("Data","Teacher-positive rate bn 78.3% vs en 27.4% (confounded)","78.3 / 27.4","v0.2/03_DATASET_STATISTICS.csv","RECOMPUTED","not prevalence"),
("Data","26,854 parsed teacher log entries; ~USD 0.364 logged paid-API charges","26,854 / 0.364","v0.2/03_DATASET_STATISTICS.csv","RECOMPUTED","excludes 7,808 KG-datagen calls; not total research cost"),
("Data","No independent NewsIntel human gold labels exist","0","v0.3/15_GOLD300_PILOT_READINESS.md; v0.4/GOLD300_DECISIONS_FOR_APPROVAL.md","RECOMPUTED","still true after v0.4"),
("Methods","All five students use xlm-roberta-base; base revision not pinned","n/a","v0.2/05_MODEL_ARCHITECTURES.md","RECORDED","revision still PENDING"),
("Methods","Evidence checkpoint paired input inferred from manifest/predictions","n/a","v0.2/05_MODEL_ARCHITECTURES.md; v0.4/model_cards/evidence.md","RECORDED","input template is in the training script"),
("Methods","NER checkpoint revision discrepancy","c2d3e275106dc vs cb9d7a923e269","v0.4/REVISION_AND_LICENCE_RECONCILIATION.md","RECOMPUTED","Hub main = c2d3e275106dc; the other string is not on the Hub"),
("Methods","Grouped-split procedure (5-word shingles, trigrams for NER, Jaccard 0.8, seed 13)","n/a","v0.3/01_LEAKAGE_REMEDIATION_REPORT.md; ml/data_splits/","RECOMPUTED","code and manifests tested; sha256 re-materialised on Colab"),
("Methods","Zero observed overlap for specified keys in v3 splits","0","v0.3/04_POST_REMEDIATION_LEAKAGE_AUDIT.json; Colab audit (v0.4)","RECOMPUTED","NER and RE re-audited on Colab: 0 FAIL checks; not leakage-free"),
("Table 3","Original -> v3 overlap: NER 17.44%, RE 97.12%, evidence 14.09%, relevance 0.53%, event 0.18%","see table","v0.3/02_SPLIT_STATISTICS_BEFORE_AFTER.csv","RECOMPUTED",""),
("Table 3","Removed 25,633 WikiANN partition violations, 60 incident keys, 2,233 NER duplicates, 17 conflicting rows, 3,992+20 evidence rows","see text","v0.3/03_SPLIT_MANIFESTS.json","RECOMPUTED",""),
("Results","Relevance F1 0.9166 (historical)","0.9166","Drive reports/generic metrics; v0.4/fp32_vs_int8/relevance_fp32.json","RECOMPUTED","FP32 inference reproduces 0.9166 on the original test split"),
("Results","Event macro-F1 0.8841 (historical)","0.8841","Drive reports/generic metrics; v0.4/fp32_vs_int8/event_type_fp32.json","RECOMPUTED","FP32 inference reproduces 0.8841 exactly on the original test split (n=1,119)"),
("Results","Evidence pooled F1 0.6865; news 0.5961","0.6865 / 0.5961","Drive reports/generic metrics","RECOMPUTED",""),
("Results","Leak-filtered evidence 0.6601 (n=11,571; CI 0.627-0.769) and news 0.5974 (n=7,479)","0.6601 / 0.5974","v0.3/filtered_original_eval.json","RECOMPUTED","the pooled CI is wide; label as diagnostic"),
("Results","NER 0.8407 historical; duplicate vs other sample F1 0.953 vs 0.813","0.8407","v0.3/ner_duplicate_effect_sample.json","RECOMPUTED","1,000-row prediction sample"),
("Results","RE macro-F1 0.7820 historical; not re-scorable","0.7820","Drive reports/generic metrics","RECORDED","pre-retraining; v3 XLM-R retrain pending integration"),
("Results","XLM-R NER on v3: entity-F1 0.8097 (P 0.799, R 0.821, n=10,918)","0.8097","Colab run (preliminary notebook output); retrain_results/ when integrated","PENDING","not yet verified from share files; manuscript still says retraining pending"),
("Results","CPU proxy NER 0.602 -> 0.508; RE 0.872 -> 0.806 (CIs overlap)","see table 5","v0.3/14_BASELINE_COMPARISON.csv; ml/evaluation/proxy_leakage.py","RECOMPUTED","not XLM-R; composition also changed"),
("Results","Relevance TF-IDF+LR 0.907 -> 0.911; event 0.849 -> 0.830","see table 5","v0.3/14_BASELINE_COMPARISON.csv","RECOMPUTED",""),
("Results","Paired conditioning gain on news evidence 0.014 (CI -0.004, 0.029) v3; 0.013 original","0.014","v0.3/14_BASELINE_COMPARISON.csv","RECOMPUTED","not significant"),
("Results","Only 278 Bangla NER test sentences (16 news); 97.5% English; 5/19 RE classes unsupported","278 / 16 / 5","v0.3/03_SPLIT_MANIFESTS.json","RECOMPUTED","joint split does not change NER/RE"),
("E2E","7,012 event-bearing articles, 9,617 silver events","7,012 / 9,617","v0.2/09_END_TO_END_EVALUATION.md","RECOMPUTED",""),
("E2E","Legacy P0: type .772, field .132, relation .032, location .016","see table 6","v0.2/09_END_TO_END_EVALUATION.md; ml/evaluation/e2e_v2.py legacy_scoring()","RECOMPUTED","reproduced exactly"),
("E2E","P2 (primary) field .311, relation .218, location .136, event recall .729","see table 6","v0.3/12_STRICT_RELAXED_EVALUATION.csv","PROVISIONAL","no human validation of the scorer; silver reference"),
("E2E","14 defects in e2e_v2; v2 relaxed headline superseded","14","v0.3/09_END_TO_END_EVALUATION audit (13_EVALUATOR_ABLATION_REPORT.md)","RECOMPUTED",""),
("E2E","12,475 of 15,032 predicted location segments unresolved in the bundled gazetteer","12,475 / 15,032","v0.3/17_REMAINING_BLOCKERS.md; 03_SPLIT_MANIFESTS.json","RECOMPUTED",""),
("E2E","Evaluator not independently judged by bilingual experts","0 judgments","v0.4/evaluator_review/; 100-case package for two reviewers","PENDING","package built; zero human judgments"),
("Performance","INT8 relevance F1 0.9155, event macro-F1 0.8796 (recorded run)","0.9155 / 0.8796","v0.2/drive_results (Aug-11 INT8 rescoring)","RECORDED","lineage-B thresholds; v0.4 FP32/INT8 on original test: see benchmark"),
("Performance","24-28 ms per 128-token classifier inference; ~0.89 GB RSS; 4 vCPU","24-28 ms","v0.2/12_COMPUTATIONAL_PERFORMANCE.csv","RECORDED","superseded by the quiet-machine v0.4 measurement: ~19 ms INT8 vs ~54 ms FP32 at batch 1 (v0.4/FP32_VS_INT8_REPORT.md); cite v0.4"),
("Performance","INT8 ~2.8x faster than FP32 at batch 1 and ~3x at batch 8 (128 tokens, 4 vCPU Xeon 2.3 GHz, ORT 1.29 vs PyTorch 2.16 eager)","2.8x","v0.4/fp32_vs_int8/latency_cpu_4threads.csv","RECOMPUTED","shared VM; run-to-run variation up to ~2x was seen in outlier rows, reruns used; tokenisation excluded"),
("Performance","INT8 accuracy cost vs FP32: relevance -0.0017 F1, event -0.0068 macro-F1 (full test); evidence -0.0084, NER -0.0161 (subsamples), RE accuracy -0.0084","see report","v0.4/fp32_vs_int8/summary.json","RECOMPUTED","evidence/NER/RE use seeded subsamples (3,000/1,500/3,000); no CIs; NER and RE most quantisation-sensitive"),
("Performance","GPU stages: 913.5 s and 1,711.1 s on L4 for 38,120 articles; 14.5 articles/s combined","14.5","v0.2/20_DRIVE_INTAKE_RECONCILIATION.md","RECOMPUTED","other stages not measured"),
("Performance","FP32 latency and full-pipeline CPU measurements are missing","n/a","v0.4/FP32_VS_INT8_REPORT.md","PENDING","FP32 latency/accuracy now measured for all five models; full-pipeline CPU throughput and cached-vs-uncached still missing"),
("Limitations","564 evidence-test documents are relevance-train articles (v3)","564","v0.4/JOINT_SPLIT_INTEGRITY.md","RECOMPUTED","joint split: 0 contaminated articles (v3: 2,366)"),
("Limitations","NER/RE lack article provenance; head/tail pair overlap 28.7%","28.7%","v0.3/04_POST_REMEDIATION_LEAKAGE_AUDIT.json; Colab re-audit","RECOMPUTED","STRUCTURAL_RISK stays"),
("Validation","Gold-300: 45 pilot + 225 test selected (222 bn / 48 en); 0 annotations","45 / 225","v0.3/15_GOLD300_PILOT_READINESS.md","RECOMPUTED","30 slots unfilled; English 17.8%"),
("Validation","100 blinded scorer cases sampled over 15 strata from 51,923 items","100 / 51,923","v0.3/08_EVALUATOR_VALIDATION_PROTOCOL.md; v0.4/evaluator_review/","RECOMPUTED","two-reviewer files built; judgments PENDING"),
("Validation","Joint article-level split across relevance, event type and evidence","0 contaminated","v0.4/JOINT_SPLIT_INTEGRITY.md; manifests/joint_split_manifest.json","RECOMPUTED","XLM-R retraining on it is PENDING (GPU)"),
("Validation","Source/temporal holdouts H1-H3 (CPU baselines only)","see holdout_baselines.csv","v0.4/HOLDOUT_EXPERIMENTS.md","RECOMPUTED","XLM-R on holdouts PENDING; H3 confounded (era x language x source)"),
("Validation","Independent Bengali news NER subset (300 sentences)","300","v0.4/bn_ner_gold/","PENDING","prepared; zero annotations; not a source-independent holdout"),
("Ethics","Dataset licences (WikiANN unknown, MultiCoNER CC-BY-4.0, FEVER CC-BY-SA-3.0+GPL-3.0, HotpotQA CC-BY-SA-4.0, DocRED MIT, SemEval no licence on card)","see text","v0.4/REVISION_AND_LICENCE_RECONCILIATION.md","RECOMPUTED","from Hub dataset cards; legal review still needed; news-source licences unverified"),
("Ethics","Audited base commit a34edb4; repository URL","a34edb49...","git history; branch preprint-validation-leakage-remediation","RECOMPUTED",""),
("Abstract","'eliminated measured train-test key overlap from five task datasets'","0","see Methods row","RECOMPUTED","wording risk: 'measured key overlap' only; keep the qualifier"),
("Abstract","'XLM-R retraining on these splits remains pending'","pending","v0.4 Colab outputs","PENDING","update after share files verified; NER done, RE finishing"),
]
cols = ["manuscript_section","claim","value","artifact","status","note"]
with open(V4/"CLAIM_EVIDENCE_MATRIX.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(rows)
from collections import Counter
c = Counter(r[4] for r in rows)
md = ["# Claim-by-claim evidence matrix (manuscript v0.3)\n","Status vocabulary: RECOMPUTED = re-derived from raw files or predictions; RECORDED = read from a package report, not re-derived; PROVISIONAL = depends on an unvalidated scorer or silver reference; PENDING = needs GPU or humans; HISTORICAL = past report, not re-checkable.\n",
      f"Counts: {dict(c)}; total {len(rows)} rows.\n","| Section | Claim | Artifact | Status | Note |","|---|---|---|---|---|"]
md += [f"| {r[0]} | {r[1]} | {r[3]} | **{r[4]}** | {r[5]} |" for r in rows]
(V4/"CLAIM_EVIDENCE_MATRIX.md").write_text("\n".join(md)+"\n",encoding="utf-8")
print(len(rows), dict(c))
