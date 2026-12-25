"""Second post-processing pass (root-folder intake, see 22_ROOT_FOLDER_INTAKE.md). Run after build_tables.py + apply_drive_intake.py."""
import csv, json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]
VF, RC = "VERIFIED_FILE", "RECOMPUTED"
def rd(n):
    with open(OUT/n, newline="", encoding="utf-8") as f: r = list(csv.reader(f))
    return r[0], r[1:]
def wr(n, h, rows):
    with open(OUT/n, "w", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(h); w.writerows(rows)

# ---------------- 07 results
h, rows = rd("07_EXPERIMENTAL_RESULTS.csv"); ix = {c: i for i, c in enumerate(h)}
for r in rows:
    if r[0] in ("R01","R02","R03","R04","N01","N02","N03"):
        r[ix["caveat"]] = "LINEAGE B (distill datasets, random_state=0): NOT the evaluation of the published Drive bundles (those are lineage A; see 22 §1). " + r[ix["caveat"]]
    if r[0] in ("M01","M02"):
        r[ix["recomputed_from_raw_predictions"]] = "yes: reproduced from cached pipeline scores on the reconstructed seed-13 split (22 §3)"
    if r[0] == "E01": r[ix["caveat"]] += " | v2 relaxed type accuracy 0.780 (CI 0.771-0.788); legacy arithmetic reproduced exactly on real data."
def add(*a): rows.append(list(a))
add("Y01","relevance","A (Drive, reconstructed)","P/R/F1 @0.098 on test with cached scores","0.8767 / 0.9625 / 0.9176","reconstructed seed-13 test (1,124) with cached pipeline scores","1046 scored","0.098166","published model (cached scores)","LLM silver (Pass-1 only)",RC,"relevance_scores.parquet joined to reconstructed split; 78 test rows unscored","22 §3","yes","published 0.8748 / 0.9626 / 0.9166 on 1,124")
add("Y02","relevance","A","F1 / R / specificity by language","bn 0.934 / 0.980 / 0.581 (n=874); en 0.737 / 0.778 / 0.807 (n=172, 63 pos)","test by language","874 / 172","0.098166","cached scores","LLM silver",RC,"same","22 §3","yes","en has 63 positives: wide CI; teacher event rate bn 78% vs en 27%")
add("Y03","event_type","A (Drive, reconstructed)","macro-F1 / is-event F1 with cached scores","0.8845 / 0.9302","reconstructed seed-13 test (1,119) cached scores","1046 scored","0.675/0.75/0.55","cached scores","LLM silver incl. no-event negatives",RC,"event_type_scores.parquet joined to reconstructed split","22 §3","yes","published 0.8841 / 0.9296; reconstruction: 11,187 kept, 8,949/1,119/1,119")
add("Y04","event_type","A","macro-F1 by language","bn 0.893 (n=851); en 0.807 (n=195; is-event F1 0.840, R 0.808)","test by language","851 / 195","same","cached scores","LLM silver",RC,"same","22 §3","yes","")
add("Y05","e2e legacy replication","real data","event-type acc / field EM / relation F1 / location F1","0.772 / 0.132 / 0.032 / 0.016 (denominator 8,348 field comparisons; 7,012 pairs)","sample_extracted_events.jsonl vs Pass-2 silver","7012","-","notebook-07 pipeline","LLM silver",RC,"legacy_scoring() in ml/evaluation/e2e_v2.py reproduces the historical numbers exactly","drive_results/e2e_v2_real/e2e_v2_summary.json","yes","validates evaluator re-implementation and data version")
add("Y06","e2e corrected (v2, relaxed headline)","real data","event-type acc / field EM / relation F1 (micro) / location F1","0.780 [0.771-0.788] / 0.320 [0.307-0.330] / 0.282 [0.275-0.287] / 0.247 [0.240-0.252]","same","6958 matched events","-","notebook-07 pipeline","LLM silver","RECOMPUTED (new evaluator, provisional)","e2e_v2 relaxed (10% numeric tolerance, district-level geo match, vocab canonicalisation); bootstrap over articles, 200 resamples","drive_results/e2e_v2_real/","yes","evaluator is new (synthetic-fixture tested only before this run): treat as provisional until reviewed. Exact variants far lower: micro relation F1 0.197, location F1 0.061")
add("Y07","e2e corrected","real data","event alignment","pred 7,012 vs ref 9,617 events: matched 6,958; event precision 0.992; event recall 0.724","same","9617 ref events","-","notebook-07 pipeline","LLM silver",RC,"Hungarian within article","drive_results/e2e_v2_real/","yes","predictor emits one event per article; 27.7% of silver events unreachable by design")
add("Y08","e2e corrected","real data","per-field F1 exact (relaxed): death / injury / crime_subtype / disaster_subtype / vehicles / location","0.234 (0.257) / 0.316 (0.326) / 0.409 (0.411) / 0.444 (0.446) / 0.301 (0.313) / 0.061 (0.247)","same","refs: 3783 / 1410 / 4347 / 1386 / 4495 / 8826","-","notebook-07 pipeline","LLM silver",RC,"per_field_relation_metrics.csv","drive_results/e2e_v2_real/","yes","death_count recall 0.166, injury 0.226; location: 26,964 predicted vs 8,826 refs (3 per ref); affected_count and yield_value F1 0")
add("Y09","e2e corrected","real data","event-type per-class F1 (accident / disaster / crime)","0.814 / 0.756 / 0.863","same","2234 / 1287 / 3391","-","notebook-07 pipeline","LLM silver",RC,"type_per_class.csv","drive_results/e2e_v2_real/","yes","crop_report (61 refs): 30 correctly typed via keyword fallback, 15 unmatched; crime recall 0.763 (399 crime->accident)")
add("Z01","relevance","A","leakage audit (reconstructed split)","exact dup 0; id overlap 0; near-dup (J>=0.8) 9 cross-split pairs; label conflicts 0","11,240 Pass-1 rows","11240","-","-","-",RC,"ml/evaluation/audit_leakage.py --scheme training_lineage","drive_results/leak_real_relevance_lineageA.json","yes","small near-duplicate leakage")
add("Z02","ner","A","leakage: test sentences identical to a training sentence","1,093 / 6,267 = 17.4% (WikiANN-train-origin 28.9%; newsintel_silver 1.2%)","test vs train token sequences","6267","-","-","-",RC,"exact token-sequence match","drive_results/leak_real_part1.json","yes","sample F1: duplicates 0.953 vs non-duplicates 0.813")
add("Z03","re","A","leakage: test pairs whose sentence also occurs in training","12,017 / 12,373 = 97.1%; identical (sentence, head, tail) 2,150 (17.4%)","test vs train","12373","-","-","-",RC,"exact sentence match","drive_results/leak_real_part1.json","yes","row-level split of entity pairs; RE metrics likely inflated")
add("Y10","relevance","A, shipped INT8 ONNX","P/R/F1/ROC-AUC @0.098 on the FULL reconstructed test set","0.8784 / 0.9559 / 0.9155 / 0.9573","reconstructed seed-13 test","1124 (TP715 FP99 FN33 TN277)","0.098166","model_int8.onnx (Drive)","LLM silver (Pass-1 only)","RECOMPUTED (measured by running the shipped graph)","analyze_int8_accuracy.py: title+newline+body, max_len 256, tokenizers 0.22.2, ORT 1.29","drive_results/int8_accuracy_published_test_splits.json","yes","published FP32 F1 0.9166: INT8 -0.11 pt; agreement with cached scores 98.4%")
add("Y11","event_type","A, shipped INT8 ONNX","macro-F1 / is-event F1 on the FULL reconstructed test set","0.8796 / 0.9296 (accident 0.900, disaster 0.817, crime 0.922)","reconstructed seed-13 test","1119","0.675/0.75/0.55","model_int8.onnx (Drive)","LLM silver incl. no-event negatives","RECOMPUTED (measured by running the shipped graph)","same","drive_results/int8_accuracy_published_test_splits.json","yes","published FP32 macro-F1 0.8841: INT8 -0.45 pt; is-event F1 identical (0.9296)")
wr("07_EXPERIMENTAL_RESULTS.csv", h, rows)

# ---------------- 03 dataset stats
h, rows = rd("03_DATASET_STATISTICS.csv"); ix = {c: i for i, c in enumerate(h)}
for r in rows:
    if r[0] == "D16":
        r[ix["dataset"]] = "Lineage-A training sets (published bundles)"; r[ix["rows"]] = "see split columns"; r[ix["train"]] = "relevance 8,992; event-type 8,949 (recon.); NER 50,130; RE 98,978; evidence 108,721"
        r[ix["val"]] = "1,124; 1,119; 6,266; 12,372; 13,619"; r[ix["test"]] = "1,124; 1,119; 6,267; 12,373; 13,469"; r[ix["status"]] = RC
        r[ix["verification_basis"]] = "Drive data/generic/processed + reconstruction of ml/training split logic from 03_pass1_results.parquet"; r[ix["notes"]] = "RESOLVED (22 §1). Relevance dataset = 11,240 Pass-1 rows (no random negatives); event-type dataset = 11,187 rows incl. 376+ no-event negatives."
    if r[0] == "D21": r[ix["notes"]] += " | Drive `recover_pass1.progress` shows 758/758 rows: a thousand-fold slip (758 -> 758,000) is a plausible but UNVERIFIED origin."
    if r[0] == "D07": r[ix["notes"]] += " | Final Drive 03_pass1_results.parquet has 11,240 rows (later snapshot than the 10,938 of the notebook outputs)."
rows.append(["D32","Cleaned corpus by source","02 clean (Drive)","Drive 02_cleaned_articles.parquet","bn+en",685214,"","","","bdnews24 393,771 (bn, 2007-2019); prothomalo 184,454 (bn, 2016-2025); bdpratidin 96,350 (bn, 2017-2020); thedailystar 6,648 (en); thefinancialexpress 2,716; unknown 1,160; newagebd 115","none",RC,"computed from parquet columns","bn 674,574 / en 10,607 after de-duplicating 33 repeated ids; published_at null 989; min date 1947-08-23 (invalid)"])
rows.append(["D33","Pass-1 silver sample composition","03 pass1 (Drive final)","Drive 03_pass1_results.parquet + cleaned","bn+en",11240,"","","","bn 8,655 (event rate 78.3%); en 2,585 (27.4%); bdnews24 3,495 (82.7%); bdpratidin 5,160 (75.3%); thedailystar 1,673 (20.7%); prothomalo 0","LLM silver (mixed teachers; 35% provenance unlogged)",RC,"join on article_id","Non-random, source-ordered; era and language confounded with source"])
rows.append(["D34","LLM call log","teacher","Drive data/llm_calls/llm_calls.jsonl","bn+en",26855,"","","","26,854 parsed (+1 corrupt); 2,369 errors (8.8%); tokens 25.04M in / 4.51M out; $0.364073; 2026-05-24 .. 2026-07-09","n/a",RC,"parsed","kg_ner_datagen 4,995 and kg_re_datagen 2,813 calls feed the superseded KG lineage (INFERRED)"])
wr("03_DATASET_STATISTICS.csv", h, rows)

# ---------------- 12 compute
h, rows = rd("12_COMPUTATIONAL_PERFORMANCE.csv")
rows = [r for r in rows if not r[0].startswith("ONNX INT8 size")]
def c(i, sc, v, u, hw, st, vb, src, note=""): rows.append([i, sc, v, u, hw, st, vb, src, note])
HW = "4 vCPU Intel Xeon 2.30 GHz, 15 GiB, no GPU (shared cloud container); ONNX Runtime 1.29.0, Python 3.13; synthetic token ids, tokenisation excluded; 3 warm-up + 10 timed runs"
for m, a, b, d_, e, rps, rss in [("relevance",25.9029,60.7067,166.4609,528.8336,48.06,883.7),("event_type",24.8552,59.5421,152.3162,464.4778,52.52,891.0),("evidence",23.8295,54.7783,149.4486,603.6083,53.53,890.4),("ner",28.1982,65.9599,188.4925,586.3384,42.44,884.1),("re",25.1412,57.4666,146.4159,558.8863,54.64,886.5)]:
    c(f"ONNX INT8 latency, {m} (median ms: b1/L128, b1/L256, b8/L128, b8/L256)", "serving CPU", f"{a} / {b} / {d_} / {e}", "ms", HW, "VERIFIED", "measured in this audit with ml/evaluation/bench_inference.py on the Drive model_int8.onnx", "drive_results/bench_int8_container_cpu.csv", f"b8/L128 throughput {rps} sentences/s; peak RSS {rss} MB; file ~278.3-278.9 MB")
c("INT8 file sizes","serving","278.3-278.9 MB each (relevance 278.913; event_type 278.914; evidence 278.913; ner 278.334; re 278.929)","MB","Drive models/generic/*_onnx","VERIFIED","file download size","Drive","FP32 model.onnx sizes not downloaded")
c("LLM teacher totals","teacher","26,854 logged calls (+1 corrupt line); 2,369 errors (8.8%); 25,036,346 tokens in / 4,511,286 out; $0.364073; 2026-05-24..2026-07-09","","Ollama (local), vLLM Qwen on A100, OpenRouter","VERIFIED","parsed from llm_calls.jsonl","drive_results/teacher_*.csv","vLLM Qwen-14B: 578/840 Pass-1 and 776/1,996 Pass-2-accident calls failed (connection errors)")
wr("12_COMPUTATIONAL_PERFORMANCE.csv", h, rows)
print("applied intake2")
