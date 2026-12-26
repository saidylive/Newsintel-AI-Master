#!/usr/bin/env python
"""Render HOLDOUT_EXPERIMENTS.md from the hold-out manifests + holdout_baselines.csv (numbers copied, not typed).

    python -m ml.evaluation.holdout_report --manifest-dir research_reports/preprint_v0.4/manifests \\
        --csv research_reports/preprint_v0.4/holdout_baselines.csv --out research_reports/preprint_v0.4/HOLDOUT_EXPERIMENTS.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

DESIGNS = [("H1_source", "H1 source hold-out"), ("H2_language_source", "H2 language/source hold-out"),
           ("H3_temporal", "H3 temporal hold-out")]
S = "<PRIVATE>"


def _fmt(v, lo, hi):
    if pd.isna(v):
        return "n/a"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if not pd.isna(lo) else f"{v:.3f}"


def _table(ct: dict, cols=None) -> list[str]:
    cols = cols or sorted({c for r in ct.values() for c in r})
    out = ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, r in ct.items():
        out.append(f"| {k} | " + " | ".join(str(r.get(c, 0)) for c in cols) + " |")
    return out


def render(manifest_dir, csv_path) -> str:
    M = {d: json.loads((Path(manifest_dir) / f"holdout_{d}_manifest.json").read_text(encoding="utf-8")) for d, _ in DESIGNS}
    df = pd.read_csv(csv_path)
    L = ["# Source / language / temporal hold-out experiments (v0.4)", "",
         "Relevance and event-type only. All designs use the SAME grouped article universe as the joint split "
         "(exact + near-duplicate + id-suffix + incident + shared-evidence-sentence groups). Hold-out members are "
         "fixed by the design; pool (train/valid) articles that share a group with any hold-out article are DROPPED "
         "(counts below), so no group straddles train/valid and test. Train/valid = grouped stratified split of the pool "
         "(8:1). Seed 13. Private files: `<private>/splits_joint/holdouts/<design>/{relevance,event_type}/{train,valid,test}.jsonl`; "
         "manifests (ids only, sha256): `manifests/holdout_<design>_manifest.json`.", "",
         "**Reading rules.** These are CPU baselines (keyword rule; TF-IDF + logistic regression), NOT the XLM-R models. Labels are silver "
         "(LLM teacher). Thresholds are chosen on valid only; test is scored once. CIs: percentile bootstrap, 1,000 draws, seed 13, "
         "resampling article groups of the test set. A hold-out changes several things at once (source, language, era, class prevalence); "
         "none of the designs isolates a single factor.", "",
         "> **H3 is confounded.** Era, language and source are almost perfectly entangled in this corpus (cross-tabulation below): "
         "every pre-2020 article except a handful is Bengali (bdnews24 2007-2009; bdpratidin 2017-2020), and every article after 2020 is English "
         "(thedailystar / thefinancialexpress / unknown). The only same-source temporal contrast is bdpratidin 2020 (test) vs bdpratidin 2017-2019 (train). "
         "A score drop in H3 therefore cannot be attributed to time alone.", ""]
    for d, title in DESIGNS:
        m = M[d]
        s = m["stats"]
        L += [f"## {title} (`{d}`)", "", m["notes"][0], ""]
        sz = s["partition_sizes"]
        L += [f"- sizes (relevance): train {sz['train']}, valid {sz['valid']}, test {sz['test']}",
              f"- dropped: {', '.join(f'{k}: {v['n']}' for k, v in m['dropped'].items())} "
              f"(groups straddling pool/hold-out: {s['groups_straddling']}; pool rows dropped: {s['pool_rows_dropped_straddling_groups']})", ""]
        L.append("Class balance (relevance partition):")
        L += ["", "| partition | n | relevant | relevant rate | languages | sources |", "|---|---|---|---|---|---|"]
        for p, c in s["class_balance"].items():
            L.append(f"| {p} | {c['n']} | {c['relevant']} | {c['relevant'] / c['n']:.3f} | {c['language']} | {c['source']} |")
        L += ["", "Partition x source:", ""] + _table(s["crosstabs"]["_part_x_source"]) + ["", "Partition x language:", ""] + \
            _table(s["crosstabs"]["_part_x_language"])
        if d == "H3_temporal":
            L += ["", "**Year x language (all articles):**", ""] + _table(s["crosstabs"]["year_x_language"]) + \
                 ["", "**Year x source (all articles):**", ""] + _table(s["crosstabs"]["year_x_source"])
        L.append("")
    L += ["## Baseline results (test; point [95% CI])", "",
          "Relevance = F1 of the positive class; event type = macro-F1 over accident/disaster/crime (types with no test positive in the slice are skipped). "
          "`joint_random` = the joint grouped random split (same code path).", "",
          "| design | task | model | slice | n test | positives | metric | value [95% CI] | precision | recall |", "|---|---|---|---|---|---|---|---|---|---|"]
    top = df[df["task"].isin(["relevance", "event_type"])]
    order = {"joint_random": 0, "H1_source": 1, "H2_language_source": 2, "H3_temporal": 3}
    for r in top.sort_values(["design", "task", "model", "slice"], key=lambda c: c.map(order) if c.name == "design" else c).itertuples():
        L.append(f"| {r.design} | {r.task} | {r.model} | {r.slice} | {r.n_test} | {r.n_positive} | {r.metric} | "
                 f"{_fmt(r.value, r.ci_lo, r.ci_hi)} | {'' if pd.isna(r.precision) else f'{r.precision:.3f}'} | {'' if pd.isna(r.recall) else f'{r.recall:.3f}'} |")
    L += ["", "Per-type F1 rows (accident / disaster / crime) are in `holdout_baselines.csv` (`task = event_type:<type>`).", "",
          "### Notes on the numbers", "",
          "- H2: the TF-IDF model is trained on Bengali text only and tested on English text; vocabularies are disjoint, so its scores "
          "reflect the failure of a monolingual lexical model, not task difficulty. The multilingual XLM-R result is the informative one and is BLOCKED.",
          "- Prevalence differs strongly between designs (see class-balance tables); F1 of the positive class moves with prevalence and is not comparable across designs without that context.",
          "- Keyword-rule scores use regexes written for these event types and EN+BN keywords; they are not tuned on any split.", "",
          "## XLM-R on the hold-outs: BLOCKED (needs a GPU)", "",
          "Status: **BLOCKED**. No GPU in this environment, and there is currently no training entry point that reads the relevance / event-type "
          "jsonl split files: `ml/training/retrain_v3.py` supports `--task ner|re` only, and `train_event_detector.py` / `train_event_classifier.py` "
          "build their own lineage-A split internally. Running XLM-R on H1-H3 therefore also needs a new (not yet written) `--task relevance|event_type` "
          "path that takes these split directories (owner decision, see report).", "",
          "Commands the Colab kit would run once that entry point exists (placeholders `$R` = source root, `$P` = private dir, `$M` = manifest dir):", "",
          "```bash",
          "python -m ml.data_splits.joint_cli materialize --source-root $R --manifest-dir $M --private-dir $P   # verifies sha256",
          "for D in H1_source H2_language_source H3_temporal; do",
          "  python -m ml.training.retrain_v3 --task relevance  --splits $P/holdouts/$D/relevance  --out $OUT/$D/relevance   # TO BE ADDED",
          "  python -m ml.training.retrain_v3 --task event_type --splits $P/holdouts/$D/event_type --out $OUT/$D/event_type  # TO BE ADDED",
          "done",
          "python -m ml.data_splits.joint_cli baselines --source-root $R --private-dir $P --out-csv holdout_baselines.csv   # CPU baselines (this report)",
          "```", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).write_text(render(a.manifest_dir, a.csv), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
