"""Recompute metrics from the Drive prediction/error files and write AGGREGATE tables only (no article text).
usage: python -I analyze_drive_intake.py <drive_intake_dir> <out_dir>"""
import sys, json, re, collections, pathlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix
IN, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
BN = re.compile(r"[\u0980-\u09FF]")
res = {}

# ---------------- evidence: recompute from raw test predictions
ev = pd.read_parquet(IN / "evidence_test_predictions.parquet")
def cls(d):
    y, p, s = d.gold.values, d.pred.values, d.prob.values
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    out = {"n": int(len(d)), "pos": int(y.sum()), "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}
    if 0 < y.sum() < len(y):
        out["roc_auc"] = round(float(roc_auc_score(y, s)), 4); out["pr_auc"] = round(float(average_precision_score(y, s)), 4)
    return out
rows = [{"slice": "ALL", **cls(ev)}]
for k in ["source", "language", "target_type"]:
    for v, g in ev.groupby(k): rows.append({"slice": f"{k}={v}", **cls(g)})
for (s, l), g in ev.groupby(["source", "language"]): rows.append({"slice": f"source={s}|language={l}", **cls(g)})
pd.DataFrame(rows).to_csv(OUT / "evidence_recomputed_classification.csv", index=False)
# threshold used?
res["evidence_pred_equals_prob_ge_0.5"] = bool(((ev.prob.values >= 0.5).astype(int) == ev.pred.values).all())
# ranking: group by (source,target) ; recall@k = fraction of groups with >=1 gold whose top-k contains a gold
def rank(d, key):
    out = {"recall@1": [], "recall@3": [], "recall@5": [], "mrr": []}
    for _, g in d.groupby(key):
        if g.gold.sum() == 0: continue
        o = g.sort_values("prob", ascending=False).gold.values
        for k in (1, 3, 5): out[f"recall@{k}"].append(int(o[:k].any()))
        out["mrr"].append(1 / (int(np.argmax(o)) + 1))
    return {"groups": len(out["mrr"]), **{k: round(float(np.mean(v)), 3) for k, v in out.items() if v}} if out["mrr"] else {"groups": 0}
# The file has no article id, so the ranking unit of the news-domain slice (article x target) cannot be rebuilt: only the
# public sources (one target per unit) are recomputable. newsintel / pooled rows are deliberately NOT emitted.
rk = []
for v, g in ev[ev.source != "newsintel"].groupby("source"): rk.append({"slice": f"source={v}", **rank(g, ["target"])})
rk.append({"slice": "newsintel (domain) and pooled", "groups": "NOT_RECOMPUTABLE: no article_id column in evidence_test_predictions.parquet"})
pd.DataFrame(rk).to_csv(OUT / "evidence_recomputed_ranking.csv", index=False)

# ---------------- NER: recompute entity-level micro P/R/F1 from the 1,000-row sample
def spans(tags):
    out, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None: out.add((start, i, typ)); start, typ = None, None
            if t.startswith("B-") or t.startswith("I-"): start, typ = i, t[2:]
    return out
ner = [json.loads(l) for l in open(IN / "ner_test_predictions.jsonl", encoding="utf-8")]
def agg(rows, bytype=False):
    tp = fp = fn = 0; per = collections.defaultdict(lambda: [0, 0, 0]); tokc = tokn = 0
    for r in rows:
        g, p = spans(r["gold"]), spans(r["pred"])
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
        for t in g & p: per[t[2]][0] += 1
        for t in p - g: per[t[2]][1] += 1
        for t in g - p: per[t[2]][2] += 1
        tokc += sum(a == b for a, b in zip(r["gold"], r["pred"])); tokn += len(r["gold"])
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
    o = {"sentences": len(rows), "gold_entities": tp + fn, "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4), "token_acc": round(tokc / max(tokn, 1), 4)}
    if bytype:
        o["per_type"] = {k: {"tp": v[0], "fp": v[1], "fn": v[2], "f1": round(2 * v[0] / max(2 * v[0] + v[1] + v[2], 1), 4), "support": v[0] + v[2]} for k, v in sorted(per.items())}
    return o
nrows = [{"slice": "ALL(sample)", **{k: v for k, v in agg(ner).items()}}]
for k in ("lang", "source"):
    for v in sorted({r[k] for r in ner}): nrows.append({"slice": f"{k}={v}", **agg([r for r in ner if r[k] == v])})
for l in ("en", "bn"):
    sub = [r for r in ner if r["lang"] == l and r["source"] in ("newsintel_silver", "weak_dict")]
    if sub: nrows.append({"slice": f"news-domain(newsintel_silver+weak_dict)|lang={l}", **agg(sub)})
pd.DataFrame(nrows).to_csv(OUT / "ner_recomputed_sample.csv", index=False)
pt = agg([r for r in ner if r["source"] == "newsintel_silver"], True)["per_type"]
json.dump(pt, open(OUT / "ner_per_type_newsintel_silver_sample.json", "w"), indent=1)
res["ner_source_counts"] = dict(collections.Counter(r["source"] for r in ner)); res["ner_lang_counts"] = dict(collections.Counter(r["lang"] for r in ner))

# ---------------- e2e error files: aggregate characterisation (no text)
jf = pd.read_csv(IN / "json_field_errors.csv", dtype=str, keep_default_na=False)
def script(s): return "bn" if BN.search(s or "") else ("none" if s in ("", "None", "[]") else "latin")
jf["gold_script"] = jf.gold.map(script); jf["pred_script"] = jf.pred.map(script)
jf.groupby(["field", "gold_script", "pred_script"]).size().rename("errors").reset_index().to_csv(OUT / "e2e_field_errors_script_matrix.csv", index=False)
jf.groupby(["field"]).size().rename("errors").reset_index().to_csv(OUT / "e2e_field_errors_by_field.csv", index=False)
jf.groupby(["event_type"]).size().rename("field_errors").reset_index().to_csv(OUT / "e2e_field_errors_by_event_type.csv", index=False)
pred_none = (jf.pred.isin(["None", "[]", ""])).groupby(jf.field).mean().round(3).rename("share_pred_missing").reset_index()
pred_none.to_csv(OUT / "e2e_field_errors_pred_missing_share.csv", index=False)
ne = pd.read_csv(IN / "ner_errors.csv", dtype=str, keep_default_na=False)
ne["gold_script"] = ne.gold.map(script); ne["pred_script"] = ne.pred.map(script)
ne.groupby(["field", "kind", "gold_script", "pred_script"]).size().rename("n").reset_index().to_csv(OUT / "e2e_location_errors_script_matrix.csv", index=False)
re_ = pd.read_csv(IN / "re_errors.csv", dtype=str, keep_default_na=False)
re_.groupby(["kind", "relation"]).size().rename("n").reset_index().sort_values("n", ascending=False).to_csv(OUT / "e2e_relation_errors_by_relation.csv", index=False)
res["e2e_counts"] = {"json_field_errors": len(jf), "location_errors": len(ne), "relation_errors": len(re_),
                     "events_in_field_errors": int(jf.event_id.nunique()), "events_in_location_errors": int(ne.event_id.nunique()),
                     "events_in_relation_errors": int(re_.event_id.nunique()),
                     "pred_event_type_unknown_share_in_field_errors": round(float((jf.event_type == "unknown").mean()), 3)}
json.dump(res, open(OUT / "drive_recompute_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
