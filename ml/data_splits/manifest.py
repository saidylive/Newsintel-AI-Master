"""Split manifests: ids/row indices only (never text), hashes, versions, seeds.

A manifest fully determines a split given the ORIGINAL source files:

* row datasets (ner, re, evidence): ``unit = "row_index"``; an index is the position in the
  concatenation ``train.jsonl + valid.jsonl + test.jsonl`` of the original files (in that order).
* article datasets (articles -> relevance + event_type): ``unit = "article_id"``.

``materialize.py`` rebuilds the split files from the originals + manifest and checks the sha256
recorded here.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST_VERSION = 1
SPLIT_VERSION = "v3"


@dataclass
class SplitResult:
    dataset: str
    unit: str
    partitions: dict[str, list]
    dropped: dict[str, list] = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "pyarrow", "sklearn", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # pragma: no cover
            out[mod] = None
    return out


def build_manifest(result: SplitResult, *, seed: int, sources: dict[str, dict],
                   materialized: dict[str, dict] | None = None) -> dict:
    return {
        "manifest_version": MANIFEST_VERSION,
        "split_version": SPLIT_VERSION,
        "dataset": result.dataset,
        "unit": result.unit,
        "seed": seed,
        "config": result.config,
        "library_versions": library_versions(),
        "sources": sources,
        "partitions": {k: {"n": len(v), "ids": list(v)} for k, v in result.partitions.items()},
        "dropped": {k: {"n": len(v), "ids": list(v)} for k, v in result.dropped.items()},
        "stats": result.stats,
        "notes": result.notes,
        "materialized": materialized or {},
        "contains_text": False,
    }


_LIST_PH = re.compile(r'"@@L(\d+)@@"')


def dumps_manifest(obj) -> str:
    """JSON with indentation but one-line scalar lists (keeps the id lists compact)."""
    stash: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        if isinstance(o, list):
            if all(isinstance(x, (int, str)) or x is None for x in o):
                stash.append(json.dumps(o, separators=(",", ":"), ensure_ascii=False))
                return f"@@L{len(stash) - 1}@@"
            return [walk(x) for x in o]
        return o

    text = json.dumps(walk(obj), indent=1, ensure_ascii=False, sort_keys=False)
    return _LIST_PH.sub(lambda m: stash[int(m.group(1))], text)


def write_manifest(manifest: dict, path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = dumps_manifest(manifest) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
