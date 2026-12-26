"""Split the EXISTING blinded review set into two independent reviewer files (A, B).

Reuses the same cases and the same private key (nothing is resampled). Each reviewer gets an independent random
row order and independent opaque case ids; the join back to the key lives in a PRIVATE mapping file.
No judgment is generated or pre-filled by this script. Output files contain article text -> private dir only.

    python -m ml.evaluation.build_reviewer_files --cases <private>/review_cases.csv --out-dir <private>/v04/evaluator_review
"""
from __future__ import annotations

import argparse
import csv
import json
import secrets
from pathlib import Path

REVIEWER_COLUMNS = ["reviewer_case_id", "item_type", "field", "context_title", "context_text", "snippet_pred",
                    "snippet_ref_evidence", "predicted_value", "reference_value", "other_reference_events"]
ENTRY_COLUMNS = ["reviewer_id", "judgment", "secondary_judgment", "confidence_1to3", "notes", "timestamp_utc"]
ALL_COLUMNS = REVIEWER_COLUMNS + ENTRY_COLUMNS
DROPPED = ("case_id", "article_id")  # original ids never reach reviewers


def build(cases: list[dict], out_dir: str | Path, seeds: dict | None = None) -> dict:
    import random
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = seeds or {"A": secrets.randbits(63), "B": secrets.randbits(63)}
    if seeds["A"] == seeds["B"]:
        raise ValueError("reviewer seeds must differ")
    mapping = {"purpose": "PRIVATE join: reviewer opaque id -> original case_id; never give to reviewers",
               "n_cases": len(cases), "seeds": seeds, "reviewers": {}}
    for rev in ("A", "B"):
        rng = random.Random(seeds[rev])
        order = list(range(len(cases)))
        rng.shuffle(order)
        ids = set()
        rows, m = [], {}
        for i in order:
            while True:
                oid = f"{rev}-{rng.getrandbits(40):010x}"
                if oid not in ids:
                    ids.add(oid)
                    break
            c = cases[i]
            row = {k: c.get(k, "") for k in REVIEWER_COLUMNS[1:]}
            row = {"reviewer_case_id": oid, **row, **{k: "" for k in ENTRY_COLUMNS}}
            rows.append(row)
            m[oid] = c["case_id"]
        mapping["reviewers"][rev] = {"opaque_to_case_id": m, "row_order_case_ids": [m[r["reviewer_case_id"]] for r in rows]}
        with open(out / f"reviewer_{rev}_cases.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        with open(out / f"reviewer_{rev}_cases.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "reviewer_id_mapping_PRIVATE.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")
    return mapping


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True, help="existing blinded review_cases.csv (private)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    with open(a.cases, newline="", encoding="utf-8") as fh:
        cases = list(csv.DictReader(fh))
    m = build(cases, a.out_dir)
    print(f"wrote reviewer_A/B files for {m['n_cases']} cases to {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
