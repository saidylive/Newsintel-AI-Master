"""Post-process the generated tables with facts verified from the Drive reports/generic folder (see 20_DRIVE_INTAKE_RECONCILIATION.md).
Run after build_tables.py / build_configs.py / build_leakage.py."""
import csv, json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]
VF = "VERIFIED_FILE"; RC = "VERIFIED_FILE+RECOMPUTED"
def rd(n):
    with open(OUT/n, newline="", encoding="utf-8") as f: r = list(csv.reader(f))
    return r[0], r[1:]
def wr(n, h, rows):
    with open(OUT/n, "w", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(h); w.writerows(rows)

# ---- 07 results
h, rows = rd("07_EXPERIMENTAL_RESULTS.csv"); ix = {c: i for i, c in enumerate(h)}
upd = {
 "M01": ("0.916614", "n=1,124 (TP720 FP103 FN28 TN273)", "0.098166", VF+"+RECOMPUTED(confusion)", "Drive reports/generic/relevance_metrics.json; relevance_confusion.png", "yes (from confusion counts)", "P 0.874848 R 0.962567 ROC-AUC 0.957097 PR-AUC 0.978104; run config 3 ep, bs16, lr2e-5, fp16, seed13. Test set = Pass-1 rows only (no random negatives); gate flags 73.2% of test rows (specificity 0.726)."),
 "M02": ("0.884117", "MISSING (test n not in file)", "acc 0.675 / dis 0.75 / crime 0.55", VF, "Drive event_type_metrics.json", "no", "micro 0.896954; is-event P/R/F1 0.9014/0.9596/0.9296; run config 3 ep, bs16, lr2e-5, pos_weight_cap 10. Not conflated with the Aug-11 INT8 value 0.9587 (different dataset)."),
 "M03": ("0.686507", "13,469 sentence rows", "0.5", RC, "Drive evidence_metrics.json; evidence_test_predictions.parquet", "yes", "P 0.5927 R 0.8155 ROC-AUC 0.8942 PR-AUC 0.7820. Pooled over newsintel 7,555 (56.1%), Re-DocRED 2,713, FEVER 1,840, HotpotQA 1,361; do not report as a domain metric."),
 "M04": ("0.596 (0.5961)", "7,555", "0.5", RC, "Drive evidence_metrics.json newsintel_slice; recomputed from predictions", "yes", "P 0.490 R 0.761 ROC-AUC 0.812; 82.6% Bengali (6,237/7,555); en F1 0.6415 (n=1,318); bn F1 0.5879."),
 "M05": ("0.840719", "full test n not in file; per-class support sums to 8,688 entities", "argmax", VF+"+sample-recompute", "Drive ner_test_metrics.json; ner_per_label_metrics.csv; ner_test_predictions.jsonl (1,000-sentence sample)", "partial (sample F1 0.831)", "P 0.825966 R 0.856008 token-acc 0.944144; sample is 82% WikiANN; Bengali news NER essentially unevaluated (2 sentences)."),
 "M06": ("0.781960", "12,373 pairs", "argmax", RC, "Drive re_test_metrics.json; re_per_relation_metrics.csv", "yes (mean of 14 per-class F1)", "accuracy 0.939303; macro over 14 classes with support (5 of 19 absent from test); excl. NO_RELATION 0.769; includes 2 starved zero-F1 classes."),
}
for r in rows:
    if r[0] in upd:
        v, n, thr, st, src, rec, cav = upd[r[0]]
        r[ix["value"]] = v; r[ix["n_eval"]] = n; r[ix["threshold"]] = thr; r[ix["status"]] = st; r[ix["verification_basis"]] = "value read from Drive report file; see 20_DRIVE_INTAKE_RECONCILIATION.md"
        r[ix["source"]] = src; r[ix["recomputed_from_raw_predictions"]] = rec; r[ix["caveat"]] = cav
    if r[0] in ("E01", "E02", "E03", "E04"):
        r[ix["status"]] = VF; r[ix["source"]] = "Drive e2e_eval_summary.json (aligned_pairs 7,012)"; r[ix["verification_basis"]] = "value read from Drive file; error files show Bengali-vs-English and unemittable relations (20 §5)"
        r[ix["caveat"]] += " | Real-data error files: location errors 94.1% gold-Latin vs pred-Bengali; 49.4% of field errors are missing predictions, 42.0% Bengali-script predictions."
    if r[0] in ("H01", "H02", "H03", "H04", "H05", "H06", "H07"):
        r[ix["status"]] = VF
        r[ix["verification_basis"]] = "value in Drive metrics file (some H-rows partly)"
def add(i, m, lin, met, val, es, n, thr, g, prov, st, vb, src, rec, cav):
    rows.append([i, m, lin, met, val, es, n, thr, g, prov, st, vb, src, rec, cav])
add("X01","evidence","A (Drive)","F1 by source (FEVER / HotpotQA / Re-DocRED / newsintel)","0.924 / 0.767 / 0.806 / 0.596","test predictions by source","1840/1361/2713/7555","0.5","FP32 (unconfirmed)","mixed",RC,"recomputed from evidence_test_predictions.parquet","20 §3","yes","newsintel positives 27.1%.")
add("X02","evidence","A (Drive)","ranking R@1 public sources","0.980 / 0.930 / 0.962","FEVER / HotpotQA / Re-DocRED","404/142/423 groups","-","FP32","human-derived public",RC,"recomputed","20 §3","yes","News-domain ranking (R@1 0.811, MRR 0.889 in file) NOT recomputable: no article id in the predictions file.")
add("X03","ner","A (Drive)","entity-F1 on 1,000-sentence test sample","0.831 (P 0.814 R 0.849)","ner_test_predictions.jsonl (sample)","1000 sentences / 1,382 entities","argmax","FP32","weak/silver+WikiANN","RECOMPUTED","own conlleval-style span extraction","20 §4","yes","sampling method unknown; sources WikiANN 82.1%, newsintel_silver 13.2%, weak_dict 4.7%, MultiCoNER 0.")
add("X04","ner","A (Drive)","entity-F1 news-domain silver slice","0.791 (P 0.743 R 0.846)","newsintel_silver rows of the sample","132 sentences / 246 entities","argmax","FP32","LLM silver (Pass-2 derived)","RECOMPUTED","same","20 §4","yes","wide CI; LOCATION 0.634 (n=75), DATE 0.537 (n=15) in this sample.")
add("X05","ner","A (Drive)","entity-F1 by language (sample)","en 0.818 / bn 0.904","sample","803 / 197 sentences","argmax","FP32","mixed","RECOMPUTED","same","20 §4","yes","Bengali rows are WikiANN; only 2 Bengali news-domain sentences.")
add("X06","pipeline (student)","staging run on L4","relevance-gate pass rate / event-type pass rate","0.8534 (39,346/46,107) / 0.9688 (38,120/39,346)","prefiltered articles","46107","gate 0.098","PyTorch","student models",VF,"Drive pipeline_funnel.json","20 §6","arithmetic","38,120 = articles with an event type; gate is non-selective.")
wr("07_EXPERIMENTAL_RESULTS.csv", h, rows)

# ---- 03 dataset stats
h, rows = rd("03_DATASET_STATISTICS.csv"); ix = {c: i for i, c in enumerate(h)}
for r in rows:
    if r[0] == "D04": r[ix["notes"]] += " RESOLVED by Drive pipeline_funnev.json: 3 duplicate article_ids removed => 46,107 unique.".replace("funnev","funnel"); r[ix["status"]] = VF
    if r[0] == "D22":
        r[ix["dataset"]] = "Student-pipeline Stage-4 output ('38,120')"; r[ix["stage"]] = "student pipeline run (L4)"; r[ix["rows"]] = 38120; r[ix["source_artifact"]] = "Drive pipeline_funnel.json"
        r[ix["class_distribution"]] = "relevance gate 39,346 of 46,107 (85.3%); event-type 38,120 of 39,346 (96.9%)"; r[ix["label_provenance"]] = "student-model outputs (not labels)"
        r[ix["status"]] = VF; r[ix["verification_basis"]] = "value read from Drive file"; r[ix["notes"]] = "RESOLVED: 38,120 = articles receiving an event type in the student pipeline run; not a silver-label count."
    if r[0] == "D23": r[ix["rows"]] = "downloaded: bn 12,000; en 40,000"; r[ix["status"]] = VF; r[ix["source_artifact"]] = "Drive 01_dataset_download_report.csv"; r[ix["verification_basis"]] = "value read from Drive file"; r[ix["notes"]] = "Used count: appears as 82.1% of a 1,000-sentence NER test sample (splits wikiann_train/validation/test pooled)."
    if r[0] == "D24": r[ix["rows"]] = "downloaded: bn 30,077; en 267,632"; r[ix["status"]] = VF; r[ix["source_artifact"]] = "Drive 01_dataset_download_report.csv"; r[ix["verification_basis"]] = "value read from Drive file (first attempt 'unavailable', retry ok)"; r[ix["notes"]] = "ABSENT from the 1,000-sentence NER test sample => INFERRED not used in the published NER."
    if r[0] == "D25": r[ix["rows"]] = "downloaded: 4,053; caps <=1,000 docs for evidence"; r[ix["source_artifact"]] = "Drive 01_dataset_download_report.csv"; r[ix["status"]] = VF; r[ix["notes"]] = "Evidence test contains 2,713 Re-DocRED rows; plain DocRED unavailable."
    if r[0] == "D26": r[ix["rows"]] = "downloaded: 10,717"; r[ix["source_artifact"]] = "Drive 01_dataset_download_report.csv"; r[ix["status"]] = VF
    if r[0] == "D27": r[ix["rows"]] = "evidence test rows: 1,840 (cap <=4,000 claims)"; r[ix["status"]] = VF; r[ix["source_artifact"]] = "Drive evidence_test_predictions.parquet"
    if r[0] == "D28": r[ix["rows"]] = "evidence test rows: 1,361 (cap <=1,500 questions)"; r[ix["status"]] = VF; r[ix["source_artifact"]] = "Drive evidence_test_predictions.parquet"
    if r[0] == "D17": r[ix["status"]] = RC; r[ix["verification_basis"]] = "recomputed from Drive predictions: 7,555 news rows; bn 6,237 (82.6%)"
    if r[0] == "D19": r[ix["class_distribution"]] += "; HAS_INJURY_COUNT 19; REPORTED_BY 48; 5 of 19 relations have zero test support"; r[ix["status"]] = VF; r[ix["verification_basis"]] = "Drive re_per_relation_metrics.csv"
    if r[0] == "D18": r[ix["rows"]] = 8688; r[ix["test"]] = "8,688 entities (support sum)"; r[ix["status"]] = VF; r[ix["verification_basis"]] = "Drive ner_per_label_metrics.csv"
    if r[0] == "D20": r[ix["status"]] = VF; r[ix["source_artifact"]] = "Drive e2e_eval_summary.json"
rows.append(["D29","Relevance lineage-A test set","published relevance eval","Drive relevance_confusion.png + relevance_metrics.json","bn+en",1124,"","","1124","positive 748 (66.5%); negative 376","LLM silver (Pass-1 rows only; no random negatives)",RC,"confusion counts TP720 FP103 FN28 TN273 reproduce P/R/F1","Total set INFERRED ~11.2k rows (80/10/10); differs from the 4,038-row Aug-11 rescoring set."])
rows.append(["D30","Evidence test set","published evidence eval","Drive evidence_test_predictions.parquet","bn+en",13469,"","","13469","gold positive 3,578 (26.6%); newsintel 7,555 (2,046 pos, 27.1%); redocred 2,713 (731); fever 1,840 (460); hotpot 1,361 (341); en 7,230 / bn 6,239",
             "mixed",RC,"computed from parquet","Newsintel slice: bn 6,237 / en 1,318."])
rows.append(["D31","NER test sample","published NER eval","Drive ner_test_predictions.jsonl","bn+en",1000,"","","1000","wikiann_train 472; wikiann_validation 179; wikiann_test 170; newsintel_silver 132; weak_dict 47; en 803 / bn 197","weak/silver+WikiANN",RC,"computed from jsonl","Sample of unknown size relative to full NER test; sampling method unknown."])
wr("03_DATASET_STATISTICS.csv", h, rows)

# ---- 08 per class
h, rows = rd("08_PER_CLASS_METRICS.csv")
rows = [r for r in rows if not (r[0] in ("ner", "re") and r[1] == "A")]
ner = {"DISASTER_TYPE":(.957,.984,.970,249),"CROP":(.967,.906,.935,32),"VEHICLE":(.920,.939,.930,527),"CRIME_TYPE":(.872,.980,.923,298),"PERSON":(.889,.926,.907,2284),"LOCATION":(.806,.837,.821,2759),"ORG":(.776,.769,.773,2302),"NUMBER":(.698,.794,.743,131),"DATE":(.450,.724,.555,105),"QUANTITY":(0,0,0,1)}
for k,(p,r_,f,s) in ner.items(): rows.append(["ner","A (Drive)",k,"P/R/F1",f"{p}/{r_}/{f}",s,VF,"Drive ner_per_label_metrics.csv","FACILITY absent from test report; QUANTITY n=1 is noise" if k=="QUANTITY" else ""])
rel = {"NO_RELATION":(.964,.937,.951,7148),"OCCURRED_IN":(.988,.996,.992,246),"OCCURRED_ON":(.950,.965,.958,457),"INVOLVES_ORG":(.583,.659,.619,85),"INVOLVES_VEHICLE":(.995,1.0,.997,197),"HAS_DEATH_COUNT":(.895,.971,.932,35),"HAS_INJURY_COUNT":(.905,1.0,.950,19),"HAS_CROP":(0,0,0,2),"HAS_PRODUCTION_AMOUNT":(0,0,0,1),"HAS_CRIME_TYPE":(.993,1.0,.996,134),"HAS_DISASTER_TYPE":(.96,1.0,.980,24),"REPORTED_BY":(.851,.833,.842,48),"LOCATED_IN":(.915,.962,.938,3419),"PART_OF":(.791,.796,.794,558)}
for k,(p,r_,f,s) in rel.items(): rows.append(["re","A (Drive)",k,"P/R/F1",f"{p}/{r_}/{f}",s,VF,"Drive re_per_relation_metrics.csv","starved class" if s<5 else ""])
for k in ["INVOLVES_PERSON","HAS_DAMAGE_COUNT","HAS_AFFECTED_COUNT","ARRESTED_BY","ALIAS_OF"]: rows.append(["re","A (Drive)",k,"F1","n/a (no test support)",0,VF,"Drive re_per_relation_metrics.csv","excluded from the 14-class macro-F1"])
ev = [("fever",.913,.935,.924,1840),("hotpot",.724,.815,.767,1361),("redocred",.734,.893,.806,2713),("newsintel",.490,.761,.596,7555),("newsintel|bn",.479,.761,.588,6237),("newsintel|en",.554,.761,.642,1318)]
for k,p,r_,f,s in ev: rows.append(["evidence","A (Drive, recomputed)",k,"P/R/F1 @0.5",f"{p}/{r_}/{f}",s,RC,"20 §3","public-source rows are far easier than news" if k=="fever" else ""])
wr("08_PER_CLASS_METRICS.csv", h, rows)

# ---- 12 compute
h, rows = rd("12_COMPUTATIONAL_PERFORMANCE.csv")
rows = [r for r in rows if not r[0].startswith("ONNX INT8 size") and not r[0].startswith("PyTorch vs ONNX")]
def c(i,sc,v,u,hw,note=""): rows.append([i,sc,v,u,hw,VF,"value read from Drive pipeline_funnel.json / inference_benchmark.json","Drive reports/generic",note])
c("Student pipeline: evidence selection (1,573,290 pairs -> 394,763 rows)","student GPU","913.5 s; 41.7 articles/s; 4.14 GB GPU","","NVIDIA L4; batch 384; max_len 128; <=40 sentences/article; top_k 3","38,120 articles")
c("Student pipeline: extraction NER->RE->KG->JSON","student GPU","1,711.1 s; 22.3 articles/s; 5.12 GB GPU","","NVIDIA L4; NER batch 192; RE batch 384; RE max_len 192","38,120 articles")
c("Student pipeline: GPU-computed stages combined","student GPU","2,624.6 s; 14.5 articles/s","","NVIDIA L4","derived 38,120/2,624.6")
c("Student pipeline: stages 0-4 (ingest, clean, prefilter, relevance, event-type)","pipeline","40.1+38.9+5.9+2.5+2.0 s (total run 2,714.0 s)","","cached artefacts (load times, not model compute)","Do not cite as compute cost")
c("pytorch_cpu_ms","serving","166.2","ms","UNSTATED: no model, batch, length, repetitions or CPU recorded","single number; unusable as a benchmark")
rows.append(["ONNX INT8 size / latency / throughput / peak RSS","serving","MISSING","","","MISSING","no bundle and no benchmark log in the Drive folder","-","Harness provided: ml/evaluation/bench_inference.py."])
rows.append(["Container used for this audit (not a system benchmark)","audit","4 vCPU Xeon 2.30 GHz, 15 GiB, no GPU","","this session","VERIFIED","lscpu","-","recorded only to avoid confusion"])
rows = [r for r in rows if not r[0].startswith("Container used for this audit") or r is rows[-1]]
wr("12_COMPUTATIONAL_PERFORMANCE.csv", h, rows)
print("applied intake to 03/07/08/12")
