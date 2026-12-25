import csv, json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]; PX = "<SCRATCH>/proxy/"
ner_o, ner_v = (json.load(open(PX + f"ner_{v}.json")) for v in ("original", "v3")); re_o, re_v = (json.load(open(PX + f"re_{v}.json")) for v in ("original", "v3"))
bl = json.load(open(PX + "baselines_v3_results.json")); fe = json.load(open(OUT / "filtered_original_eval.json"))
H = ["model", "metric", "scope", "historical_value (original split)", "original_split_check_or_filtered", "v3_leakage_controlled", "v3_ci95", "n_original_test", "n_v3_test", "evidence_status", "model_family", "interpretation_caution"]
R = []
def add(*a): R.append(list(a))
f = lambda x: "" if x is None else (round(x, 4) if isinstance(x, float) else x)
ci = lambda d: f"[{d[0]}, {d[1]}]"
# --- XLM-R published models (historical) + their independent re-checks
add("relevance", "F1 @0.098", "all test", 0.9166, "recomputed 0.9176 from cached scores (n=1,046); INT8 graph 0.9155 (n=1,124)", "NOT_RETRAINED", "", 1124, 1124, "HISTORICAL + RECOMPUTED", "XLM-R (published)", "leak audit: 6-7 test rows near-duplicate of train (0.5%): removing them changes F1 by <= 0.004 (bound); 25 incident-overlap rows by <= 0.015")
b = fe["relevance"]["bounds_removing_25_rows"]; add("relevance", "F1 bound after removing leaked rows", "all test", 0.9166, f"[{b['min_f1_after_removal']}, {b['max_f1_after_removal']}] (25 rows, worst/best case)", "NOT_RETRAINED", "", 1124, 1124, "RECOMPUTED (bound)", "XLM-R (published)", "bound, not a point estimate")
add("event_type", "macro-F1", "all test", 0.8841, "recomputed 0.8845 from cached scores (n=1,046); INT8 0.8796 (n=1,119)", "NOT_RETRAINED", "", 1119, 1119, "HISTORICAL + RECOMPUTED", "XLM-R (published)", "2 test rows (0.18%) near-duplicate of train")
e = fe["evidence"]
add("evidence", "pooled F1", "all test", 0.6865, f"{e['filtered_all']['f1']} after removing {e['removed_rows']} leaked rows (n={e['filtered_all']['n']})", "NOT_RETRAINED", ci(e["filtered_all"]["f1_ci95_grouped_by_source_target"]), 13469, e["filtered_all"]["n"], "RECOMPUTED", "XLM-R (published)", "leak is concentrated in FEVER (1,800 of 1,840 rows removed); pooled score is dominated by easy public rows")
n_ = e["source=newsintel"]; add("evidence", "F1", "news-domain", 0.5961, f"{n_['filtered']['f1']} after removing {n_['removed']} rows (n={n_['filtered']['n']})", "NOT_RETRAINED", "", 7555, n_["filtered"]["n"], "RECOMPUTED", "XLM-R (published)", "news-domain score is essentially unaffected (0.5961 -> 0.5974)")
add("ner", "entity-F1", "all test", 0.8407, "sample (1,000 sentences) 0.831; duplicates 0.953 vs non-duplicates 0.813", "PENDING (XLM-R retrain not executed)", "", 6267, 10918, "HISTORICAL; PENDING", "XLM-R (published)", "17.44% of original test sentences duplicate training; v3 test is ~90% WikiANN-test and ~97.5% English")
add("re", "macro-F1 (supported classes)", "all test", 0.7820, "", "PENDING (XLM-R retrain not executed)", "", 12373, 12371, "HISTORICAL; PENDING", "XLM-R (published)", "97.12% of original test pairs share a training sentence; 5 of 19 relations have no test support in either version")
# --- CPU proxy experiments (executed; NOT XLM-R)
add("ner", "entity-F1", "all test", "n/a", ner_o["test_all"]["f1"], ner_v["test_all"]["f1"], ci(ner_v["test_all"]["ci95"]["f1"]), ner_o["n_test_sentences"], ner_v["n_test_sentences"], "RECOMPUTED (CPU proxy)", "per-token hashed-feature SGD classifier (NOT XLM-R)", f"original CI {ci(ner_o['test_all']['ci95']['f1'])}; composition changed (test sources differ) so the drop is not caused by leakage removal alone")
add("ner", "entity-F1", "original test: duplicate vs unseen sentences", "n/a", f"dup {ner_o['test_duplicate_sentences_only']['f1']} vs unseen {ner_o['test_unseen_sentences_only']['f1']}", "n/a", "", ner_o["n_test_sentences"], "", "RECOMPUTED (CPU proxy)", "CPU proxy", f"{ner_o['test_sentences_identical_to_train']} duplicate test sentences ({ner_o['test_sentences_identical_to_train_rate']})")
add("ner", "entity-F1", "news-domain (newsintel_silver)", "n/a", ner_o["by_source"]["newsintel_silver"]["f1"], ner_v["by_source"]["newsintel_silver"]["f1"], "", ner_o["by_source"]["newsintel_silver"]["sentences"], ner_v["by_source"]["newsintel_silver"]["sentences"], "RECOMPUTED (CPU proxy)", "CPU proxy", "closest like-for-like comparison")
add("ner", "entity-F1", "Bengali", "n/a", ner_o["by_language"]["bn"]["f1"], ner_v["by_language"]["bn"]["f1"], "", ner_o["by_language"]["bn"]["sentences"], ner_v["by_language"]["bn"]["sentences"], "RECOMPUTED (CPU proxy)", "CPU proxy", "Bengali eval shrinks 1,248 -> 278 sentences (WikiANN-bn is highly self-duplicated); v3 Bengali is 262 WikiANN + 16 news")
add("re", "macro-F1 (supported classes)", "all test", "n/a", re_o["test_all"]["macro_f1_supported_classes"], re_v["test_all"]["macro_f1_supported_classes"], ci(re_v["test_all"]["ci95"]["macro_f1_supported_classes"]), re_o["n_test"], re_v["n_test"], "RECOMPUTED (CPU proxy)", "TF-IDF + LinearSVC (NOT XLM-R)", f"original CI {ci(re_o['test_all']['ci95']['macro_f1_supported_classes'])}; intervals overlap; unique test sentences 7,733 -> {re_v['test_unique_sentences']} (many pairs per sentence): composition changed")
add("re", "accuracy", "all test", "n/a", re_o["test_all"]["accuracy"], re_v["test_all"]["accuracy"], ci(re_v["test_all"]["ci95"]["accuracy"]), re_o["n_test"], re_v["n_test"], "RECOMPUTED (CPU proxy)", "CPU proxy", "")
# --- cheap baselines on both partitions
ao, av = bl["articles_original"], bl["articles_v3"]
for m, nm in (("rule_keyword", "keyword rule"), ("tfidf_lr", "TF-IDF + LR")):
    a, b = ao["relevance"][m], av["relevance"][m]; add("relevance", "F1", f"baseline: {nm}", "n/a", f(a["f1"]["value"]), f(b["f1"]["value"]), ci([f(b["f1_ci95"]["lo"]), f(b["f1_ci95"]["hi"])]), 1124, 1124, "RECOMPUTED (CPU baseline)", nm, "original = reconstructed lineage-A split; not comparable with the lineage-B MiniLM+LR baselines")
    add("event_type", "macro-F1", f"baseline: {nm}", "n/a", ao["event_type"][m]["macro_f1"], av["event_type"][m]["macro_f1"], "", 1119, 1119, "RECOMPUTED (CPU baseline)", nm, "")
for k, o_, v_ in (("evidence", "evidence_original", "evidence_v3"),):
    for var in ("unconditioned", "target_conditioned"):
        a = bl[o_]["classifiers_newsintel_test"]["variants"][var]; b = bl[v_]["classifiers_newsintel_test"]["variants"][var]
        add("evidence", "F1 (fixed threshold 0.5)", f"baseline: {var} classifier, news-domain", "n/a", f(a["f1"]["value"]), f(b["f1"]["value"]), ci([f(b["f1_ci"]["lo"]), f(b["f1_ci"]["hi"])]), a["n"], b["n"], "RECOMPUTED (CPU baseline)", "TF-IDF + LR", "")
with open(OUT / "07_COMPONENT_METRICS_BEFORE_AFTER.csv", "w", newline="") as fh: w = csv.writer(fh); w.writerow(H); w.writerows(R)
print(len(R), "rows")
