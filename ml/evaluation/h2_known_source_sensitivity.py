#!/usr/bin/env python
"""H2 (English-source holdout) sensitivity: known-source test articles only vs the 286 'unknown'-source articles reported separately.

Same code path as ``holdout_baselines`` (rule + TF-IDF/LR, thresholds from the unchanged validation split, grouped bootstrap).
Only the TEST partition is filtered; train and valid are the H2 files unchanged. This is NOT a source-independent evaluation
(the 'unknown' articles may come from any outlet); it only shows how much they move the result.
"""
import argparse, csv, json
from pathlib import Path

from ml.data_splits import io as sio
from ml.data_splits.joint_cli import article_groups, load_joint_frame  # same helpers the baselines CLI uses
from ml.evaluation.holdout_baselines import CSV_FIELDS, design_rows, load_design


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", required=True); ap.add_argument("--private-dir", required=True); ap.add_argument("--out-csv", required=True)
    a = ap.parse_args(argv)
    fr, _ = load_joint_frame(a.source_root); ev = sio.load_rows(a.source_root, "evidence"); gr = article_groups(fr, ev)
    gmap = dict(zip(fr["article_id"], gr.group_of.tolist()))
    base = Path(a.private_dir) / "holdouts" / "H2_language_source"; D = load_design(base); rows = []
    for name, keep in (("H2_all_as_registered", lambda s: True), ("H2_known_source_only", lambda s: s != "unknown"), ("H2_unknown_source_only", lambda s: s == "unknown")):
        E = {t: {p: (v if p != "test" else v[v["source"].map(keep)].reset_index(drop=True)) for p, v in sp.items()} for t, sp in D.items()}
        print(name, {t: len(E[t]["test"]) for t in E}); rows += design_rows(name, E, gmap)
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS); w.writeheader()
        for r in rows: w.writerow({k: ("" if r[k] is None else (round(r[k], 4) if isinstance(r[k], float) else r[k])) for k in CSV_FIELDS})
    print("wrote", a.out_csv); return 0


if __name__ == "__main__":
    raise SystemExit(main())
