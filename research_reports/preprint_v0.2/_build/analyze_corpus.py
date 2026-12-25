"""Aggregate corpus tables from 02_cleaned_articles.parquet + Pass-1 + prefilter decisions (no text written to drive_results).
Also writes (to a scratch path, NOT the package) the text/label parquet for the relevance leakage audit.
usage: python -I analyze_corpus.py <intake2_dir> <out_dir> <scratch_dir>"""
import sys, json, pathlib
import pyarrow.parquet as pq, pandas as pd, numpy as np
IN, OUT, SCR = map(pathlib.Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True); SCR.mkdir(parents=True, exist_ok=True)
S = IN / "data/staging"
p1 = pd.read_parquet(S / "03_pass1_results.parquet"); ids = set(p1.article_id)
dec = pd.read_parquet(S / "02b_prefilter_decisions.parquet", columns=["article_id", "kept"])
kept = set(dec.article_id[dec.kept])
pf = pq.ParquetFile(S / "02_cleaned_articles.parquet"); print(pf.metadata.num_rows, pf.schema_arrow.names)
meta, text = [], {}
for b in pf.iter_batches(batch_size=50000, columns=["article_id", "title", "body", "source", "language", "published_at", "word_count"]):
    d = b.to_pandas()
    sel = d[d.article_id.isin(ids)]
    for r in sel.itertuples(): text[r.article_id] = ((r.title or "") + ". " + (r.body or ""))[:2000]
    meta.append(d[["article_id", "source", "language", "published_at", "word_count"]])
M = pd.concat(meta, ignore_index=True); M = M.drop_duplicates("article_id", keep="first").reset_index(drop=True)  # 33 duplicate ids in the cleaned parquet
M["published_at"] = pd.to_datetime(M.published_at, utc=True, errors="coerce"); M["month"] = M.published_at.dt.strftime("%Y-%m")
res = {"cleaned_rows_raw": int(pf.metadata.num_rows), "unique_ids": int(M.article_id.nunique()), "published_min": str(M.published_at.min()), "published_max": str(M.published_at.max()), "published_null": int(M.published_at.isna().sum())}
sl = M.groupby(["source", "language"]).agg(articles=("article_id", "size"), words_median=("word_count", "median"), pub_min=("published_at", "min"), pub_max=("published_at", "max")).reset_index()
sl["pub_min"] = sl.pub_min.dt.strftime("%Y-%m-%d"); sl["pub_max"] = sl.pub_max.dt.strftime("%Y-%m-%d"); sl.to_csv(OUT / "corpus_cleaned_source_language.csv", index=False)
M.groupby(["language", "month"]).size().rename("articles").reset_index().to_csv(OUT / "corpus_cleaned_language_month.csv", index=False)
M["kept"] = M.article_id.isin(kept)
M.groupby(["language", "source"]).agg(cleaned=("kept", "size"), prefilter_kept=("kept", "sum")).assign(keep_rate=lambda x: (x.prefilter_kept / x.cleaned).round(4)).reset_index().to_csv(OUT / "corpus_prefilter_by_source_language.csv", index=False)
J = p1.merge(M.drop(columns=["kept"]), on="article_id", how="left")
J["event"] = ~J.no_event
J.groupby(["language", "source"]).agg(pass1=("event", "size"), event_rate=("event", "mean")).round(4).reset_index().to_csv(OUT / "corpus_pass1_by_source_language.csv", index=False)
J.groupby("language").agg(pass1=("event", "size"), event_rate=("event", "mean")).round(4).reset_index().to_csv(OUT / "corpus_pass1_by_language.csv", index=False)
J.groupby(["source"]).agg(pass1=("event","size"), event_rate=("event","mean")).round(4).reset_index().to_csv(OUT / "corpus_pass1_by_source.csv", index=False)
J.groupby("month").size().rename("pass1").reset_index().to_csv(OUT / "corpus_pass1_by_month.csv", index=False)
res["pass1_language_counts"] = J.language.value_counts(dropna=False).to_dict(); res["pass1_missing_in_cleaned"] = int(J.source.isna().sum())
res["cleaned_language_counts"] = M.language.value_counts().to_dict(); res["prefilter_kept_language_counts"] = M[M.kept].language.value_counts().to_dict()
# text/label parquet for the relevance leakage audit, in parquet order (= training order)
rel = pd.DataFrame({"text": [text.get(a, "") for a in p1.article_id], "label": (~p1.no_event.values).astype(int)}); rel["article_id"] = p1.article_id.values
rel.to_parquet(SCR / "relevance_lineageA.parquet", index=False); res["relevance_rows_with_text"] = int((rel.text.str.len() > 0).sum())
json.dump(res, open(OUT / "corpus_summary.json", "w"), indent=1); print(json.dumps(res, indent=1)[:2500])
