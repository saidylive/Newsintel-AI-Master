"""Rebuild v3 split files (WITH text) from the ORIGINAL files + a manifest.

    python -m ml.data_splits materialize --source-root R --manifest-dir research_reports/preprint_v0.3/manifests \\
        --out-dir <private dir>/splits_v3

Row datasets (ner / re / evidence): the original ``<d>_{train,valid,test}.jsonl`` are concatenated
in that order; the manifest row indices select the rows of every v3 partition (original order
within a partition, original key order within a row).  Articles: the Pass-1 / cleaned-corpus text is
re-read for the manifest ``article_id`` lists and written to ``relevance/`` and ``event_type/``.

Outputs are deterministic jsonl (``ensure_ascii=False``, ``\\n`` line endings) so their sha256 can
be compared with ``manifest["materialized"]``.  The output directory is PRIVATE (it contains text).
"""
from __future__ import annotations

import json
from pathlib import Path

from .io import ORIG_SPLITS, load_rows
from .manifest import sha256_file

EVENT_FLAGS = ("has_accident", "has_disaster", "has_crime")
ART_FIELDS = ["article_id", "text", "relevant", "has_accident", "has_disaster", "has_crime",
              "has_crop_report", "combo", "language", "source"]


def write_jsonl(path, rows) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _clean(v):
    import numpy as np
    if isinstance(v, np.generic):
        return v.item()
    return v


def materialize_rows(root, manifest: dict, out_dir) -> dict:
    ds = manifest["dataset"]
    df = load_rows(root, ds).drop(columns=["orig_split"])
    out = {}
    for part, spec in manifest["partitions"].items():
        recs = df.loc[sorted(spec["ids"])].to_dict("records")
        recs = [{k: _clean(v) for k, v in r.items()} for r in recs]
        p = Path(out_dir) / ds / f"{part}.jsonl"
        n = write_jsonl(p, recs)
        out[f"{ds}/{part}.jsonl"] = {"rows": n, "sha256": sha256_file(p)}
    return out


def materialize_articles(root, manifest: dict, out_dir, frame=None) -> dict:
    from .split_articles import load_article_frame
    fr = frame if frame is not None else load_article_frame(root)[0]
    fr = fr.set_index("article_id", drop=False)
    out = {}
    for part, spec in manifest["partitions"].items():
        sub = fr.loc[sorted(spec["ids"])]
        recs = []
        for r in sub.to_dict("records"):
            recs.append({"article_id": r["article_id"], "text": r["text"], "relevant": int(r["relevant"]),
                         **{f: int(bool(r[f])) for f in (*EVENT_FLAGS, "has_crop_report")},
                         "combo": r["combo"], "language": r["language"], "source": r["source"]})
        p = Path(out_dir) / "relevance" / f"{part}.jsonl"
        n = write_jsonl(p, recs)
        out[f"relevance/{part}.jsonl"] = {"rows": n, "sha256": sha256_file(p)}
        ev = [r for r in recs if r["relevant"] == 0 or any(r[f] for f in EVENT_FLAGS)]
        p2 = Path(out_dir) / "event_type" / f"{part}.jsonl"
        n2 = write_jsonl(p2, ev)
        out[f"event_type/{part}.jsonl"] = {"rows": n2, "sha256": sha256_file(p2)}
    return out


def materialize(root, manifest: dict, out_dir, frame=None) -> dict:
    if manifest["dataset"] == "articles":
        return materialize_articles(root, manifest, out_dir, frame)
    return materialize_rows(root, manifest, out_dir)


def verify(manifest: dict, got: dict) -> list[str]:
    """Differences between recorded and rebuilt file hashes (empty list == identical)."""
    bad = []
    for k, v in manifest.get("materialized", {}).items():
        if k not in got:
            bad.append(f"missing {k}")
        elif got[k]["sha256"] != v["sha256"] or got[k]["rows"] != v["rows"]:
            bad.append(f"mismatch {k}")
    return bad
