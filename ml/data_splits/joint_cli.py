"""CLI for the JOINT split + hold-out designs (preprint v0.4).

    python -m ml.data_splits.joint_cli build       --source-root R --manifest-dir M --private-dir P
    python -m ml.data_splits.joint_cli materialize --source-root R --manifest-dir M --private-dir P2
    python -m ml.data_splits.joint_cli audit       --source-root R --private-dir P --v3-dir V3 --out-dir OUT
    python -m ml.data_splits.joint_cli baselines   --source-root R --private-dir P --out-csv OUT.csv

``build`` writes (a) ``M/joint_split_manifest.json`` + ``M/holdout_<design>_manifest.json`` (ids / row
indices / sha256 only, never text) and (b) the PRIVATE split files under ``P`` (relevance/, event_type/,
evidence/ with the v3 file schemas; hold-outs under ``P/holdouts/<design>/{relevance,event_type}``).
``materialize`` rebuilds the private files from the ORIGINAL sources + manifests and verifies sha256.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import io as sio
from .manifest import build_manifest, library_versions, read_manifest, sha256_file, write_manifest
from .materialize import materialize_articles, materialize_rows
from .split_joint import (HOLDOUT_DESIGNS, JOINT_VERSION, article_groups, build_joint_articles,
                          build_joint_evidence, class_balance, holdout_split, load_joint_frame)

JOINT_MANIFEST = "joint_split_manifest.json"


def _sources(root) -> dict:
    out = {}
    for ds in ("articles", "evidence"):
        for name, p in sio.source_files(root, ds).items():
            key = name if ds == "articles" else f"evidence_{name}"
            out[key] = {"path": str(Path(p).relative_to(root)), "sha256": sha256_file(p), "bytes": Path(p).stat().st_size}
    return out


def _mat_articles(root, partitions: dict, out_dir, frame, prefix=""):
    got = materialize_articles(root, {"dataset": "articles", "partitions": partitions}, out_dir, frame)
    return {prefix + k: v for k, v in got.items()}


def _mat_evidence(root, partitions: dict, out_dir):
    return materialize_rows(root, {"dataset": "evidence", "partitions": partitions}, out_dir)


def _manifest(kind: str, res, seed, sources, extra=None) -> dict:
    m = build_manifest(res, seed=seed, sources=sources)
    m["split_version"] = JOINT_VERSION
    m["kind"] = kind
    if extra:
        m.update(extra)
    return m


def cmd_build(a) -> int:
    root, seed = a.source_root, a.seed
    P = Path(a.private_dir)
    M = Path(a.manifest_dir)
    sources = _sources(root)
    fr, info = load_joint_frame(root)
    ev = sio.load_rows(root, "evidence")
    print(f"frame {len(fr):,} articles; evidence rows {len(ev):,}")
    if "joint" in a.what or "all" in a.what:
        res_a, gr = build_joint_articles(fr, ev, seed)
        res_a.stats["load_info"] = info
        art_part = {i: k for k, s in enumerate(("train", "valid", "test")) for i in res_a.partitions[s]}
        res_e = build_joint_evidence(ev, art_part, seed)
        mat = _mat_articles(root, {k: {"ids": v} for k, v in res_a.partitions.items()}, P, fr)
        mat.update(_mat_evidence(root, {k: {"ids": v} for k, v in res_e.partitions.items()}, P))
        man = {"manifest_version": 1, "split_version": JOINT_VERSION, "seed": seed, "contains_text": False,
               "library_versions": library_versions(), "sources": sources,
               "articles": {"unit": "article_id", "config": res_a.config,
                            "partitions": {k: {"n": len(v), "ids": v} for k, v in res_a.partitions.items()},
                            "stats": res_a.stats},
               "evidence": {"unit": "row_index", "config": res_e.config,
                            "partitions": {k: {"n": len(v), "ids": v} for k, v in res_e.partitions.items()},
                            "dropped": {k: {"n": len(v), "ids": v} for k, v in res_e.dropped.items()},
                            "stats": res_e.stats},
               "notes": ["NER/RE news rows carry no article ids: their v3 splits are NOT part of the joint partition.",
                         "Public evidence documents (fever/hotpot/redocred) are assigned independently of articles."],
               "materialized": mat}
        h = write_manifest(man, M / JOINT_MANIFEST)
        print("joint:", {k: len(v) for k, v in res_a.partitions.items()},
              "evidence:", {k: len(v) for k, v in res_e.partitions.items()},
              "dropped", sum(len(v) for v in res_e.dropped.values()), "manifest", h[:12])
    if "holdouts" in a.what or "all" in a.what:
        gr = article_groups(fr, ev)
        for d in HOLDOUT_DESIGNS:
            res = holdout_split(fr, gr.group_of, d, seed)
            fr_idx = fr.set_index("article_id", drop=False)
            res.stats["class_balance"] = {s: class_balance(fr_idx.loc[v]) for s, v in res.partitions.items()}
            out = P / "holdouts" / d
            mat = _mat_articles(root, {k: {"ids": v} for k, v in res.partitions.items()}, out, fr)
            art_sources = {k: v for k, v in sources.items() if not k.startswith("evidence_")}
            man = _manifest("holdout", res, seed, art_sources, {"materialized": mat})
            h = write_manifest(man, M / f"holdout_{d}_manifest.json")
            print(d, res.stats["partition_sizes"], "dropped", {k: len(v) for k, v in res.dropped.items()}, h[:12])
    return 0


def cmd_materialize(a) -> int:
    root = a.source_root
    M = Path(a.manifest_dir)
    P = Path(a.private_dir)
    rc = 0
    fr = None
    paths = [M / JOINT_MANIFEST] + [M / f"holdout_{d}_manifest.json" for d in HOLDOUT_DESIGNS]
    for p in paths:
        if not p.exists():
            continue
        man = read_manifest(p)
        bad_src = [k for k, s in man["sources"].items() if sha256_file(Path(root) / s["path"]) != s["sha256"]]
        if bad_src:
            print(f"{p.name}: SOURCE HASH MISMATCH {bad_src}; not materializing", file=sys.stderr)
            rc = 1
            continue
        if fr is None:
            fr, _ = load_joint_frame(root)
        if p.name == JOINT_MANIFEST:
            got = _mat_articles(root, man["articles"]["partitions"], P, fr)
            got.update(_mat_evidence(root, man["evidence"]["partitions"], P))
        else:
            got = _mat_articles(root, man["partitions"], P / "holdouts" / man["config"]["design"], fr)
        bad = [k for k, v in man["materialized"].items()
               if k not in got or got[k]["sha256"] != v["sha256"] or got[k]["rows"] != v["rows"]]
        print(f"{p.name}: {'OK identical to recorded sha256 (%d files)' % len(man['materialized']) if not bad else bad}")
        rc |= bool(bad)
    return int(rc)


def cmd_audit(a) -> int:
    from ml.evaluation.audit_joint import run_audit
    return run_audit(a.source_root, a.private_dir, a.v3_dir, a.out_dir, a.manifest_dir)


def cmd_baselines(a) -> int:
    from ml.evaluation.holdout_baselines import run_baselines
    return run_baselines(a.source_root, a.private_dir, a.out_csv, a.out_json)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.data_splits.joint_cli", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("materialize", cmd_materialize)):
        p = sub.add_parser(name)
        p.add_argument("--source-root", required=True)
        p.add_argument("--manifest-dir", required=True)
        p.add_argument("--private-dir", required=True)
        p.add_argument("--seed", type=int, default=13)
        p.add_argument("--what", nargs="+", default=["all"], choices=["joint", "holdouts", "all"])
        p.set_defaults(fn=fn)
    pa = sub.add_parser("audit")
    pa.add_argument("--source-root", required=True)
    pa.add_argument("--private-dir", required=True, help="joint private dir (relevance/ event_type/ evidence/ holdouts/)")
    pa.add_argument("--v3-dir", required=True, help="v3 private dir (splits_v3)")
    pa.add_argument("--manifest-dir", required=True)
    pa.add_argument("--out-dir", required=True)
    pa.set_defaults(fn=cmd_audit)
    pb = sub.add_parser("baselines")
    pb.add_argument("--source-root", required=True)
    pb.add_argument("--private-dir", required=True)
    pb.add_argument("--out-csv", required=True)
    pb.add_argument("--out-json", default=None)
    pb.set_defaults(fn=cmd_baselines)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
