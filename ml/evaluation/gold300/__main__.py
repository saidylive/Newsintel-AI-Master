"""CLI: python -m ml.evaluation.gold300 <subcommand> ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ml.evaluation.gold300 import adjudicate, agreement, evaluate, export, sampling, validate
from ml.evaluation.gold300.common import read_records, write_json, write_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.gold300")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="stratified, group-aware pilot/test sampling")
    s.add_argument("--accepted", nargs="+", default=[], help="rule-accepted pool files")
    s.add_argument("--rejected", nargs="+", default=[], help="rule-rejected pool files")
    s.add_argument("--out", required=True, help="output dir (selection.jsonl + manifest.json)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--quotas", help="JSON {pilot|test: {stratum: {pool: n}}}")
    s.add_argument("--stratum-col", default="candidate_stratum")
    s.add_argument("--near-dup-threshold", type=float, default=0.8)
    s.add_argument("--group-threshold", type=float, default=0.4)

    e = sub.add_parser("export", help="blinded annotator export + private key")
    e.add_argument("--selection", required=True)
    e.add_argument("--split", choices=["pilot", "test"], required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--key-out", required=True, help="private key path, OUTSIDE --out")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--salt", default="gold300")

    v = sub.add_parser("validate", help="offset/schema/completeness validation")
    v.add_argument("--annotations", required=True)
    v.add_argument("--export", required=True, help="annotator export JSONL (source of body text)")
    v.add_argument("--report")

    a = sub.add_parser("agreement", help="inter-annotator agreement")
    a.add_argument("--a", required=True)
    a.add_argument("--b", required=True)
    a.add_argument("--bootstrap", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--report")

    j = sub.add_parser("adjudicate", help="queue / merge")
    j.add_argument("mode", choices=["queue", "merge"])
    j.add_argument("--a", required=True)
    j.add_argument("--b", required=True)
    j.add_argument("--export", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--decisions", help="merge: adjudicator JSONL")
    j.add_argument("--allow-pending", action="store_true")

    m = sub.add_parser("evaluate", help="score predictions vs human gold")
    m.add_argument("--gold", required=True)
    m.add_argument("--predictions", required=True)
    m.add_argument("--key", help="private key file, enables stratum/pool breakdowns")
    m.add_argument("--bootstrap", type=int, default=1000)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--report")

    args = ap.parse_args(argv)
    if args.cmd == "sample":
        quotas = json.load(open(args.quotas)) if args.quotas else None
        params = sampling.SampleParams(seed=args.seed, stratum_col=args.stratum_col,
                                       near_dup_threshold=args.near_dup_threshold,
                                       group_threshold=args.group_threshold)
        rows, man = sampling.sample(args.accepted, args.rejected, params, quotas)
        out = Path(args.out)
        write_jsonl(out / "selection_PRIVATE.jsonl", rows)
        write_json(out / "manifest.json", man)
        print(sampling.summarize(man))
    elif args.cmd == "export":
        print(export.write_export(args.selection, args.split, args.out, args.key_out,
                                  args.seed, args.salt))
    elif args.cmd == "validate":
        rep = validate.validate_file(args.annotations, args.export)
        if args.report:
            write_json(args.report, rep)
        print(f"annotations, {rep['n_annotations']:,}; errors, {rep['n_errors']:,}; "
              f"warnings, {rep['n_warnings']:,}")
        for who, r in rep["annotators"].items():
            print(f"  {who}: {r['annotated']:,} annotated, completeness {r['completeness']:.3f}, "
                  f"errors {r['errors']}, warnings {r['warnings']}")
        return 1 if rep["n_errors"] else 0
    elif args.cmd == "agreement":
        rep = agreement.run(args.a, args.b, args.bootstrap, args.seed)
        if args.report:
            write_json(args.report, rep)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.cmd == "adjudicate":
        arts = adjudicate.load_articles(args.export)
        A, B = read_records(args.a), read_records(args.b)
        if args.mode == "queue":
            q = adjudicate.build_queue(A, B, arts)
            write_jsonl(args.out, q["queue"])
            print(f"queued, {q['n_queued']:,} of {q['n_both']:,} double-annotated "
                  f"(agreed {q['n_agreed']:,}; single-annotator {q['n_only_one_annotator']:,})")
        else:
            r = adjudicate.merge_gold(A, B, read_records(args.decisions), arts, args.allow_pending)
            write_jsonl(args.out, r["gold"])
            print(f"gold, {len(r['gold']):,} (adjudicated {r['n_adjudicated']:,}); "
                  f"pending {len(r['pending']):,}; invalid {len(r['invalid']):,}")
    elif args.cmd == "evaluate":
        rep = evaluate.run(args.gold, args.predictions, args.key, args.bootstrap, args.seed)
        if args.report:
            write_json(args.report, rep)
        print(evaluate.format_summary(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
