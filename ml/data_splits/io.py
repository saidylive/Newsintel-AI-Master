"""Original-file loading shared by the split builders, materializer and audit.

Layout of the (private) source root ``R``::

    R/data/generic/processed/{ner,re,evidence}_{train,valid,test}.jsonl
    R/data/staging/03_pass1_results.parquet
    R/data/staging/02_cleaned_articles.parquet
    R/data/staging/09_located_events.parquet      (incident keys)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ORIG_SPLITS = ("train", "valid", "test")
ROW_DATASETS = ("ner", "re", "evidence")


def processed_dir(root) -> Path:
    return Path(root) / "data" / "generic" / "processed"


def staging_dir(root) -> Path:
    return Path(root) / "data" / "staging"


def source_files(root, dataset: str) -> dict[str, Path]:
    """Name -> path of the original files a dataset is built from."""
    if dataset in ROW_DATASETS:
        return {s: processed_dir(root) / f"{dataset}_{s}.jsonl" for s in ORIG_SPLITS}
    if dataset == "articles":
        st = staging_dir(root)
        return {"pass1": st / "03_pass1_results.parquet", "cleaned": st / "02_cleaned_articles.parquet",
                "located_events": st / "09_located_events.parquet"}
    raise ValueError(dataset)


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_rows(root, dataset: str) -> pd.DataFrame:
    """Concatenate original train/valid/test; index = global row index; ``orig_split`` column."""
    frames = []
    for s in ORIG_SPLITS:
        d = pd.DataFrame(read_jsonl(processed_dir(root) / f"{dataset}_{s}.jsonl"))
        d["orig_split"] = s
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    return df


def read_cleaned_subset(path, ids: set[str], batch_rows: int = 20000) -> pd.DataFrame:
    """Rows of the cleaned corpus whose article_id is in ``ids`` (streamed, order preserved)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    parts = []
    for b in pf.iter_batches(batch_size=batch_rows, columns=["article_id", "title", "body", "source", "language"]):
        d = b.to_pandas()
        d = d[d["article_id"].isin(ids)]
        if len(d):
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["article_id", "title", "body", "source", "language"])


def article_text(title, body) -> str:
    """Same construction as the training notebooks: title + newline + body, stripped."""
    return f"{title or ''}\n{body or ''}".strip()


def suffix_of(article_id: str) -> str | None:
    """Hash suffix after the first '__' (``kaggle__<hash>`` -> ``<hash>``)."""
    s = str(article_id)
    return s.split("__", 1)[1] if "__" in s else None


def prefix_of(article_id: str) -> str:
    s = str(article_id)
    return s.split("__", 1)[0] if "__" in s else ""


def pass1_frame(root) -> pd.DataFrame:
    """Pass-1 rows exactly as the training notebooks filter them (dryrun ids dropped)."""
    p1 = pd.read_parquet(source_files(root, "articles")["pass1"])
    p1 = p1[~p1["article_id"].astype(str).str.contains("dryrun", case=False, na=False)]
    return p1.reset_index(drop=True)


def event_combo(row) -> str:
    """Event-combination stratum: no_event / accident / disaster / crime / crop_report / '+'-joined."""
    parts = [n for n, f in (("accident", row["has_accident"]), ("disaster", row["has_disaster"]),
                            ("crime", row["has_crime"]), ("crop_report", row["has_crop_report"])) if bool(f)]
    if parts:
        return "+".join(parts)
    return "no_event"
