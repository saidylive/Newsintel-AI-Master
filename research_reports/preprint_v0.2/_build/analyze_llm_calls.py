"""Aggregate-only analysis of llm_calls.jsonl (no prompts/responses are written out).
usage: python -I analyze_llm_calls.py <intake2_dir> <out_dir>"""
import sys, json, pathlib, collections
import pandas as pd, numpy as np
IN, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rows, bad = [], 0
for l in open(IN / "data/llm_calls/llm_calls.jsonl", encoding="utf-8", errors="replace"):
    l = l.strip()
    if not l: continue
    try: rows.append(json.loads(l))
    except Exception: bad += 1
L = pd.DataFrame(rows); L["ok"] = L["error"].isna()
L["pm"] = L.provider.astype(str) + "/" + L.model.astype(str)
res = {"lines_parsed": len(L), "bad_lines": bad, "first_ts": str(L.timestamp.min()), "last_ts": str(L.timestamp.max()),
       "errors": int((~L.ok).sum()), "error_rate": round(float((~L.ok).mean()), 4), "unique_request_hashes": int(L.request_hash.nunique()),
       "tokens_in": int(L.prompt_tokens.fillna(0).sum()), "tokens_out": int(L.completion_tokens.fillna(0).sum()), "cost_usd": round(float(L.est_cost_usd.fillna(0).sum()), 6)}
g = L.groupby(["pass", "pm"]).agg(calls=("ok", "size"), errors=("ok", lambda s: int((~s).sum())), mean_latency_ms=("latency_ms", "mean"),
    p50_latency_ms=("latency_ms", "median"), tokens_in=("prompt_tokens", "sum"), tokens_out=("completion_tokens", "sum"), cost_usd=("est_cost_usd", "sum")).round(3).reset_index()
g.to_csv(OUT / "teacher_calls_by_pass_model.csv", index=False)
L.groupby("pm").agg(calls=("ok", "size"), errors=("ok", lambda s: int((~s).sum())), cost_usd=("est_cost_usd", "sum"),
    first=("timestamp", "min"), last=("timestamp", "max")).reset_index().to_csv(OUT / "teacher_calls_by_model.csv", index=False)
# error taxonomy (first 60 chars normalised, no content)
E = L[~L.ok].error.astype(str).str.replace(r"[0-9a-f]{8,}", "#", regex=True).str.replace(r"\d+", "N", regex=True).str.slice(0, 70)
E.value_counts().head(15).rename_axis("error_class").reset_index(name="n").to_csv(OUT / "teacher_error_classes.csv", index=False)
# Pass-1 label provenance: final successful call per article for articles in 03_pass1_results
p1 = pd.read_parquet(IN / "data/staging/03_pass1_results.parquet")
ok1 = L[(L["pass"] == "pass1") & L.ok].sort_values("timestamp")
last = ok1.groupby("article_id").tail(1).set_index("article_id")
m = p1.set_index("article_id").join(last[["pm", "latency_ms"]], how="left")
res["pass1_rows"] = len(p1); res["pass1_rows_with_logged_successful_call"] = int(m.pm.notna().sum())
prov = m.assign(pm=m.pm.fillna("(no logged call: pre-log / recovered)")).groupby("pm").agg(articles=("no_event", "size"), event_rate=("no_event", lambda s: round(float((~s).mean()), 4)),
        mean_top_conf=("top_confidence", "mean")).round(4).reset_index().sort_values("articles", ascending=False)
prov.to_csv(OUT / "teacher_pass1_label_provenance.csv", index=False)
# multiple distinct models per article (re-labelled)?
multi = ok1.groupby("article_id").pm.nunique(); res["pass1_articles_labelled_by_>1_model"] = int((multi > 1).sum())
# Pass-2 provenance per type
for t in ("accident", "disaster", "crime", "crop_report"):
    s = L[(L["pass"] == f"pass2_{t}") & L.ok].groupby("pm").size().rename("successful_calls")
    s.reset_index().assign(pass_=f"pass2_{t}").to_csv(OUT / f"teacher_pass2_{t}_models.csv", index=False)
# Pass-1 saturation by model from logged responses (parse only the numbers)
conf = []
for pm_, c in ok1.groupby("pm"):
    vals = []
    for r in c.response_content.dropna().head(4000):
        try:
            o = json.loads(r); vals += [float(e.get("confidence")) for e in (o.get("events") or []) if e.get("confidence") is not None]
        except Exception: pass
    if vals: conf.append({"model": pm_, "events_with_conf": len(vals), "mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4), "share_ge_0.95": round(float(np.mean(np.array(vals) >= .95)), 4), "share_lt_0.7": round(float(np.mean(np.array(vals) < .7)), 4)})
pd.DataFrame(conf).to_csv(OUT / "teacher_pass1_confidence_by_model.csv", index=False)
json.dump(res, open(OUT / "teacher_summary.json", "w"), indent=1); print(json.dumps(res, indent=1))
