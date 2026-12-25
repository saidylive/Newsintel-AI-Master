"""CLI: ``python -m ml.data_splits {build,materialize,verify}``.

build        build v3 splits from the original files, write manifests (no text) and the private
             materialized split files.
combine      merge the per-dataset manifests into one file (03_SPLIT_MANIFESTS.json).
materialize  rebuild split files from ORIGINAL files + existing manifests and compare sha256.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import io as sio
from .manifest import (SplitResult, build_manifest, read_manifest, sha256_file, write_manifest)
from .materialize import materialize, verify

DATASETS = ("ner", "re", "evidence", "articles")


def _sources(root, dataset: str) -> dict:
    out = {}
    for name, p in sio.source_files(root, dataset).items():
        out[name] = {"path": str(Path(p).relative_to(root)), "sha256": sha256_file(p),
                     "bytes": Path(p).stat().st_size}
    return out


def _build_one(dataset: str, root, seed: int, extra: dict):
    if dataset == "ner":
        from .split_ner import build_ner_split
        return build_ner_split(sio.load_rows(root, "ner"), seed), None
    if dataset == "re":
        from .split_re import build_re_split
        return build_re_split(sio.load_rows(root, "re"), seed), None
    if dataset == "evidence":
        from .split_evidence import build_evidence_split
        return build_evidence_split(sio.load_rows(root, "evidence"), seed), None
    from .split_articles import build_articles_split, corpus_duplicate_report, load_article_frame
    fr, info = load_article_frame(root)
    res = build_articles_split(fr, seed)
    res.stats["load_info"] = info
    if not extra.get("skip_corpus_report"):
        res.stats["corpus_duplicate_report"] = corpus_duplicate_report(root)
    return res, fr


def cmd_build(a) -> int:
    for ds in (DATASETS if "all" in a.datasets else a.datasets):
        res, frame = _build_one(ds, a.source_root, a.seed, {"skip_corpus_report": a.skip_corpus_report})
        _finish(ds, res, frame, a)
    return 0


def _finish(ds: str, res: SplitResult, frame, a) -> None:
    man = build_manifest(res, seed=a.seed, sources=_sources(a.source_root, ds))
    got = materialize(a.source_root, man, Path(a.private_dir), frame)
    man["materialized"] = got
    path = Path(a.manifest_dir) / f"{ds}_split_manifest.json"
    h = write_manifest(man, path)
    print(f"{ds}: " + ", ".join(f"{k}={v['n']}" for k, v in man["partitions"].items())
          + f" dropped={sum(v['n'] for v in man['dropped'].values())} manifest_sha256={h[:12]}")


def cmd_materialize(a) -> int:
    rc = 0
    for ds in (DATASETS if "all" in a.datasets else a.datasets):
        man = read_manifest(Path(a.manifest_dir) / f"{ds}_split_manifest.json")
        # fail early if the original sources changed
        mismatched = [name for name, spec in man["sources"].items()
                      if sha256_file(Path(a.source_root) / spec["path"]) != spec["sha256"]]
        if mismatched:
            print(f"{ds}: SOURCE HASH MISMATCH for {mismatched}; not materializing", file=sys.stderr)
            rc = 1
            continue
        got = materialize(a.source_root, man, Path(a.private_dir))
        bad = verify(man, got)
        print(f"{ds}: {'OK identical to recorded sha256' if not bad else bad}")
        rc |= bool(bad)
    return int(rc)


def cmd_combine(a) -> int:
    """Combine the per-dataset manifests into one JSON (full contents + pointers + sha256)."""
    import hashlib

    from .manifest import dumps_manifest
    out = {"split_version": "v3", "contains_text": False, "per_dataset_manifest_dir": a.pointer_dir, "datasets": {},
           "pointers": {}}
    for ds in DATASETS:
        p = Path(a.manifest_dir) / f"{ds}_split_manifest.json"
        txt = p.read_text(encoding="utf-8")
        out["datasets"][ds] = json.loads(txt)
        out["pointers"][ds] = {"path": f"{a.pointer_dir}/{p.name}", "sha256": hashlib.sha256(txt.encode()).hexdigest()}
    Path(a.out).write_text(dumps_manifest(out) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.data_splits", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("materialize", cmd_materialize)):
        p = sub.add_parser(name)
        p.add_argument("--source-root", required=True, help="private root with data/generic/processed, data/staging")
        p.add_argument("--manifest-dir", required=True)
        p.add_argument("--private-dir", required=True, help="PRIVATE output dir for split files (contain text)")
        p.add_argument("--datasets", nargs="+", default=["all"], choices=[*DATASETS, "all"])
        p.add_argument("--seed", type=int, default=13)
        p.add_argument("--skip-corpus-report", action="store_true")
        p.set_defaults(fn=fn)
    pc = sub.add_parser("combine")
    pc.add_argument("--manifest-dir", required=True)
    pc.add_argument("--out", required=True)
    pc.add_argument("--pointer-dir", default="research_reports/preprint_v0.3/manifests")
    pc.set_defaults(fn=cmd_combine)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
