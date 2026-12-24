#!/usr/bin/env python
"""Ablation study for the evidence selector: change one thing, retrain, compare.

Every variant is trained by ``ml/training/train_evidence_selector.py`` itself, on
the same splits, and scored on the same untouched test file. Variants write to
``models/generic/ablation/`` and ``reports/generic/ablation/``, never over the
real model.

    python ml/evaluation/evidence_ablation.py                     # all variants, 3 seeds
    python ml/evaluation/evidence_ablation.py --list              # show the variants
    python ml/evaluation/evidence_ablation.py --variants full no_condition --seeds 13
    python ml/evaluation/evidence_ablation.py --report-only       # rebuild the tables

Finished runs are skipped, so after a Colab disconnect just run it again. Model
weights are deleted after each run unless ``--keep-models`` is given. Training
settings come from ``ml/configs/evidence_selection.yaml``; override them for all
variants with e.g. ``NEWSINTEL_EVIDENCE_SELECTION_BATCH_SIZE=64``.

Writes ``reports/generic/ablation/evidence_ablation.{json,csv}``. ``delta`` is the
variant's recall@1 minus the full model's, on NewsIntel test targets, with a 95%
bootstrap interval resampled over documents.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_CHECKOUT = Path(__file__).resolve().parents[2]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from ml.common.runlog import backup_files, read_jsonl  # noqa: E402
from ml.common.splits import file_sha256  # noqa: E402
from ml.inference.export_onnx import _root  # noqa: E402

PUBLIC_SOURCES = ["redocred", "fever", "hotpot"]
FULL = {"condition": "full", "class_weighting": True, "balance_sources": True, "train_sources": []}
# name → (what it tests, settings changed from FULL)
VARIANTS: dict[str, tuple[str, dict]] = {
    "full": ("published setup", {}),
    "no_condition": ("sentence only, no target", {"condition": "none"}),
    "type_only": ("target type and event, no target text", {"condition": "type_only"}),
    "no_description": ("target without its description", {"condition": "no_description"}),
    "no_source_balancing": ("no source-balanced sampling", {"balance_sources": False}),
    "no_class_weighting": ("unweighted loss", {"class_weighting": False}),
    "newsintel_only": ("train on NewsIntel data only", {"train_sources": ["newsintel"]}),
    "public_only": ("train on public data only", {"train_sources": PUBLIC_SOURCES}),
}
SLICES = {
    "newsintel": lambda r: r["source"] == "newsintel",
    "newsintel_bn": lambda r: r["source"] == "newsintel" and r["language"] == "bn",
    "newsintel_en": lambda r: r["source"] == "newsintel" and r["language"] == "en",
    "all": lambda r: True,
}
METRICS = ("recall@1", "recall@3", "mrr", "ndcg@5", "f1")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def run_dir(root: Path, variant: str, seed: int) -> Path:
    return root / "reports" / "generic" / "runs" / "ablation" / f"{variant}_seed{seed}"


def data_hashes(root: Path) -> dict[str, str]:
    processed = root / "data" / "generic" / "processed"
    return {s: file_sha256(processed / f"evidence_{s}.jsonl") for s in ("train", "valid", "test")}


def train(root: Path, variant: str, seed: int, hashes: dict, keep_model: bool) -> None:
    tag = f"{variant}_seed{seed}"
    settings = {**FULL, **VARIANTS[variant][1]}
    done = run_dir(root, variant, seed) / "done.json"
    record = {"settings": settings, "seed": seed, "data_sha256": hashes}
    if done.exists() and json.loads(done.read_text()) == record:
        print(f"ablation, {tag} already done")
        return
    done.unlink(missing_ok=True)

    env = {**os.environ, "NEWSINTEL_ROOT": str(root), "NEWSINTEL_EVIDENCE_VARIANT": tag,
           "NEWSINTEL_OVERWRITE": "1",  # only ever this variant's own folder
           "MPLBACKEND": "Agg",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(_CHECKOUT), os.environ.get("PYTHONPATH")]))}
    for key, value in {**settings, "seed": seed, "export_onnx": False}.items():
        env[f"NEWSINTEL_EVIDENCE_SELECTION_{key.upper()}"] = json.dumps(value).strip('"')

    log = run_dir(root, variant, seed).parent / f"{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"ablation, training {tag} → {log}", flush=True)
    with open(log, "w") as f:
        code = subprocess.run(
            [sys.executable, str(_CHECKOUT / "ml/training/train_evidence_selector.py")],
            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"{tag} failed with exit code {code}; see {log}")
    done.write_text(json.dumps(record, indent=2) + "\n")
    if not keep_model:
        shutil.rmtree(root / "models" / "generic" / "ablation" / "evidence" / tag, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Scoring (same ranking definitions as the training script)
# --------------------------------------------------------------------------- #
def rank_groups(rows: list[dict]) -> dict[tuple, dict]:
    """(document, target type, target) → ranking metrics, for rankable groups."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["document_id"], r["target_type"], r["target"])].append((r["prob"], r["gold"]))

    def dcg(labels):
        return sum(x / np.log2(k + 2) for k, x in enumerate(labels))

    out = {}
    for key, group in groups.items():
        labels = [gold for _, gold in sorted(group, key=lambda x: -x[0])]
        n_pos = sum(labels)
        if not n_pos or len(labels) < 2:
            continue
        out[key] = {"recall@1": float(labels[0]),
                    "recall@3": sum(labels[:3]) / min(n_pos, 3),
                    "mrr": 1.0 / (labels.index(1) + 1),
                    "ndcg@5": float(dcg(labels[:5]) / dcg(sorted(labels, reverse=True)[:5]))}
    return out


def slice_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {}
    from sklearn.metrics import f1_score

    ranked = rank_groups(rows)
    out = {m: float(np.mean([g[m] for g in ranked.values()])) if ranked else None
           for m in METRICS if m != "f1"}
    out["f1"] = float(f1_score([r["gold"] for r in rows], [int(r["prob"] >= 0.5) for r in rows],
                               zero_division=0))
    out["groups"] = len(ranked)
    return out


def per_group_recall(runs: list[list[dict]]) -> dict[tuple, float]:
    """recall@1 per NewsIntel group, averaged over seeds."""
    values = defaultdict(list)
    for rows in runs:
        for key, m in rank_groups([r for r in rows if SLICES["newsintel"](r)]).items():
            values[key].append(m["recall@1"])
    return {k: float(np.mean(v)) for k, v in values.items()}


def bootstrap_delta(variant: dict, full: dict, samples: int = 10_000) -> dict | None:
    """Paired difference in recall@1, resampling documents (targets share a document)."""
    by_doc = defaultdict(list)
    for key in variant.keys() & full.keys():
        by_doc[key[0]].append(variant[key] - full[key])
    if not by_doc:
        return None
    sums = np.array([sum(v) for v in by_doc.values()])
    counts = np.array([len(v) for v in by_doc.values()])
    rng = np.random.default_rng(13)
    draws = np.empty(samples)
    for i in range(samples):
        pick = rng.integers(0, len(sums), len(sums))
        draws[i] = sums[pick].sum() / counts[pick].sum()
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"delta": float(sums.sum() / counts.sum()), "ci95": [float(low), float(high)],
            "documents": len(by_doc)}


def report(root: Path, variants: list[str], seeds: list[int]) -> dict:
    hashes = data_hashes(root)
    runs: dict[str, dict[int, list[dict]]] = {}
    for v in variants:
        for seed in seeds:
            done = run_dir(root, v, seed) / "done.json"
            # Results from a different dataset are not comparable.
            if done.exists() and json.loads(done.read_text())["data_sha256"] == hashes:
                runs.setdefault(v, {})[seed] = read_jsonl(run_dir(root, v, seed) / "test_predictions.jsonl")

    body = {"data_sha256": hashes, "variants": {}}
    for v, by_seed in runs.items():
        entry = {"description": VARIANTS[v][0], "settings": {**FULL, **VARIANTS[v][1]},
                 "seeds": sorted(by_seed), "slices": {}}
        for name, keep in SLICES.items():
            per_seed = [slice_metrics([r for r in rows if keep(r)]) for rows in by_seed.values()]
            stats = {}
            for m in METRICS:
                values = [s[m] for s in per_seed if s.get(m) is not None]
                if values:
                    stats[m] = {"mean": float(np.mean(values)),
                                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}
            if stats:
                stats["groups"] = per_seed[0]["groups"]
                entry["slices"][name] = stats
        # Compare over the seeds both runs have, so the pairing is like for like.
        shared = sorted(set(by_seed) & set(runs.get("full", {})))
        if v != "full" and shared:
            entry["recall@1_vs_full"] = bootstrap_delta(
                per_group_recall([by_seed[s] for s in shared]),
                per_group_recall([runs["full"][s] for s in shared]))
        body["variants"][v] = entry
    return body


def write_report(out: Path, body: dict) -> None:
    backup_files(out, ("evidence_ablation.*",))
    out.mkdir(parents=True, exist_ok=True)
    (out / "evidence_ablation.json").write_text(json.dumps(body, indent=2) + "\n")
    rows = []
    for v, entry in body["variants"].items():
        delta = entry.get("recall@1_vs_full") or {}
        for name, stats in entry["slices"].items():
            row = {"variant": v, "slice": name, "seeds": len(entry["seeds"]), "groups": stats["groups"]}
            for m in METRICS:
                if m in stats:
                    row[f"{m}_mean"], row[f"{m}_std"] = stats[m]["mean"], stats[m]["std"]
            if name == "newsintel" and delta:
                row.update(delta=delta["delta"], ci95_low=delta["ci95"][0], ci95_high=delta["ci95"][1])
            rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "evidence_ablation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'variant':<22}{'seeds':>6}{'recall@1 (NewsIntel)':>24}{'delta vs full [95% CI]':>32}")
    for v, entry in body["variants"].items():
        r1 = entry["slices"].get("newsintel", {}).get("recall@1")
        d = entry.get("recall@1_vs_full")
        score = "—" if not r1 else f"{r1['mean']:.3f}" + (f" ± {r1['std']:.3f}" if r1["std"] is not None else "")
        change = f"{d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else ""
        print(f"{v:<22}{len(entry['seeds']):>6}{score:>24}{change:>32}")
    print(f"\nablation, wrote {out}/evidence_ablation.json and .csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[13, 14, 15])
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--list", action="store_true", help="show the variants and exit")
    args = ap.parse_args()

    if args.list:
        for name, (what, changes) in VARIANTS.items():
            print(f"{name:<22}{what}  {changes or ''}")
        return 0

    root = _root()
    failed = []
    if not args.report_only:
        hashes = data_hashes(root)
        for seed in args.seeds:  # seed by seed, so a partial run still compares all variants
            for variant in args.variants:
                try:
                    train(root, variant, seed, hashes, args.keep_models)
                except RuntimeError as exc:
                    failed.append(f"{variant}_seed{seed}")
                    print(f"ablation, {exc}")

    write_report(root / "reports" / "generic" / "ablation",
                 report(root, list(VARIANTS), args.seeds))
    if failed:
        print(f"ablation, FAILED runs: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
