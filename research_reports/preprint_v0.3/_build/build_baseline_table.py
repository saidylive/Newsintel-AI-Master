import csv, json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]
d = json.load(open("<SCRATCH>/proxy/baselines_v3_results.json"))
rows = []; H = ["task", "partition_version", "method", "scope", "metric", "value", "ci95_lo", "ci95_hi", "n", "status", "note"]
v = lambda x: x["value"] if isinstance(x, dict) and "value" in x else x
def add(task, ver, method, scope, metric, val, lo=None, hi=None, n=None, note=""):
    rows.append([task, ver, method, scope, metric, "" if val is None else round(float(val), 4), "" if lo is None else round(float(lo), 4), "" if hi is None else round(float(hi), 4), n if n is not None else "", "RECOMPUTED (CPU baseline; not XLM-R)", note])
def block(task, ver, method, scope, b, n=None):
    ci = b.get("f1_ci95") or {}
    add(task, ver, method, scope, "F1", v(b["f1"]), ci.get("lo"), ci.get("hi"), b.get("n"))
    add(task, ver, method, scope, "precision", v(b["precision"]), n=b.get("n")); add(task, ver, method, scope, "recall", v(b["recall"]), n=b.get("n"))
for key, ver in (("articles_original", "original (lineage A reconstructed, seed 13)"), ("articles_v3", "v3 grouped split")):
    a = d[key]
    for m in ("rule_keyword", "tfidf_lr"):
        b = a["relevance"][m]; note = f"threshold selected on valid = {b['threshold_selected_on_valid']}" if "threshold_selected_on_valid" in b else "predict positive iff keyword regex hit"
        block("relevance", ver, m, "all test", b); rows[-3][-1] = rows[-2][-1] = rows[-1][-1] = rows[-1][-1] + " | " + note
        for lang, lb in b.get("by_language", {}).items(): add("relevance", ver, m, f"language={lang}", "F1", v(lb["f1"]), n=lb["n"])
    for m in ("rule_keyword", "tfidf_lr"):
        e = a["event_type"][m]; add("event_type", ver, m, "macro over 3 types", "macro-F1", e["macro_f1"], n=a["event_type"]["sizes"]["test"])
        for t, tb in e["per_type"].items():
            ci = tb.get("f1_ci95") or {}; add("event_type", ver, m, f"type={t}", "F1", v(tb["f1"]), ci.get("lo"), ci.get("hi"), tb.get("n"))
for key, ver in (("evidence_original", "original"), ("evidence_v3", "v3 (leaked rows dropped from valid/test)")):
    e = d[key]
    for scope, bk in (("all test", "bm25_all"), ("news-domain test", "bm25_newsintel")):
        if bk in e:
            for meth in ("bm25", "random"):
                r = e[bk].get(meth)
                if not r: continue
                h = r["hit@1"]; ci = h.get("ci", {}); add("evidence", ver, f"retrieval:{meth}", scope, "hit@1", v(h), ci.get("lo"), ci.get("hi"), r["units"])
                if "mrr" in r: add("evidence", ver, f"retrieval:{meth}", scope, "MRR", v(r["mrr"]), n=r["units"])
    for scope, ck in (("all test", "classifiers_all_test"), ("news-domain test", "classifiers_newsintel_test")):
        c = e[ck]
        for var, b in c["variants"].items():
            ci = b.get("f1_ci", {}); add("evidence", ver, f"classifier:{var}", scope, "F1", v(b["f1"]), ci.get("lo"), ci.get("hi"), b["n"], "threshold fixed at 0.5; trained on the same train rows")
            add("evidence", ver, f"classifier:{var}", scope, "ROC-AUC", b.get("roc_auc"), n=b["n"])
        dd = c.get("paired_f1_diff_conditioned_minus_unconditioned")
        if dd: add("evidence", ver, "classifier: conditioned - unconditioned", scope, "paired F1 difference", dd.get("point"), dd.get("lo"), dd.get("hi"), c["split"]["test_rows"], "grouped paired bootstrap")
with open(OUT / "14_BASELINE_COMPARISON.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(H); w.writerows(rows)
print(len(rows), "rows")
import collections
for r in rows:
    if r[4] in ("F1", "macro-F1", "hit@1", "paired F1 difference") and r[3] in ("all test", "macro over 3 types", "news-domain test") and not r[2].startswith("retrieval:random"):
        print(r[0][:9], "|", r[1][:12], "|", r[2][:34], "|", r[3][:14], "|", r[4], r[5], r[6], r[7])
