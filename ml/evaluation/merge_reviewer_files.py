"""Adapter: two independent reviewer files -> the files ``ml.evaluation.validate_evaluator`` expects.

``validate_evaluator`` is NOT modified. It wants ``--key`` (private review_key), ``--reviewer-a`` / ``--reviewer-b``
CSVs with ``case_id`` + ``judgment`` and an ``--adjudicated`` CSV (``case_id, final_judgment``). This script:

  merge   reviewer files (opaque per-reviewer ids) --mapping--> reviewer_A.csv / reviewer_B.csv keyed by the original
          case_id; checks (valid codes, one reviewer_id per file, A != B, no unknown/duplicate ids, completeness),
          freezes SHA-256 of the submitted files, writes an adjudication queue for the disagreements.
  adjudicate  adjudicator-filled queue -> adjudicated.csv for ALL judged cases (agreed cases carried over,
          disagreements from the adjudicator who must be a third person).

It never fabricates a judgment: blank stays blank (and is reported).

    python -m ml.evaluation.merge_reviewer_files merge --mapping M.json --reviewer-a FA --reviewer-b FB --out-dir D [--cases review_cases.csv]
    python -m ml.evaluation.merge_reviewer_files adjudicate --queue D/adjudication_queue.csv --merged-dir D --out D/adjudicated.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ml.evaluation.validate_evaluator import norm_code  # reuse the code normaliser; nothing is extended

OUT_COLUMNS = ["case_id", "reviewer_id", "judgment", "secondary_judgment", "confidence_1to3", "notes", "timestamp_utc"]


class MergeError(ValueError):
    pass


def _read(path: str | Path) -> list[dict]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def map_reviewer(rev: str, path: str | Path, mapping: dict, require_complete: bool = False) -> tuple[list[dict], dict]:
    m = mapping["reviewers"][rev]["opaque_to_case_id"]
    rows = _read(path)
    seen, out, problems = set(), [], []
    rids, blank, bad_code = set(), 0, []
    for r in rows:
        oid = (r.get("reviewer_case_id") or "").strip()
        if oid not in m:
            problems.append(f"unknown reviewer_case_id {oid!r} (not from reviewer {rev}'s file?)")
            continue
        if oid in seen:
            problems.append(f"duplicate {oid}")
            continue
        seen.add(oid)
        raw = (r.get("judgment") or "").strip()
        code = norm_code(raw)
        if raw and not code:
            bad_code.append((oid, raw))
        if not raw:
            blank += 1
        if (r.get("reviewer_id") or "").strip():
            rids.add(r["reviewer_id"].strip())
        out.append({"case_id": m[oid], "reviewer_id": (r.get("reviewer_id") or "").strip(), "judgment": code or "",
                    "secondary_judgment": (r.get("secondary_judgment") or "").strip(),
                    "confidence_1to3": (r.get("confidence_1to3") or "").strip(), "notes": r.get("notes") or "",
                    "timestamp_utc": (r.get("timestamp_utc") or "").strip()})
    missing = set(m) - seen
    if missing:
        problems.append(f"{len(missing)} cases missing from the file")
    if bad_code:
        problems.append(f"{len(bad_code)} invalid judgment codes, e.g. {bad_code[:3]} (allowed CSM, IM, AI, IRL, IMP, IEA)")
    if len(rids) != 1:
        problems.append(f"reviewer_id must be one non-empty value per file, found {sorted(rids)}")
    if require_complete and blank:
        problems.append(f"{blank} blank judgments")
    return out, {"reviewer": rev, "n_rows": len(rows), "n_judged": len(out) - blank, "n_blank": blank,
                 "reviewer_id": next(iter(rids)) if len(rids) == 1 else None, "problems": problems, "sha256_submitted": sha256(path)}


def merge(mapping_path, file_a, file_b, out_dir, cases_path=None, require_complete=True) -> dict:
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ra, rep_a = map_reviewer("A", file_a, mapping, require_complete)
    rb, rep_b = map_reviewer("B", file_b, mapping, require_complete)
    problems = rep_a["problems"] + rep_b["problems"]
    if rep_a["reviewer_id"] and rep_a["reviewer_id"] == rep_b["reviewer_id"]:
        problems.append("reviewers A and B carry the same reviewer_id: not independent")
    if rep_a["sha256_submitted"] == rep_b["sha256_submitted"]:
        problems.append("identical submitted files")
    report = {"status": "REFUSED" if problems else "MERGED", "problems": problems, "A": rep_a, "B": rep_b}
    if problems:
        (out / "merge_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        raise MergeError("; ".join(problems))
    _write(out / "reviewer_A.csv", ra, OUT_COLUMNS)
    _write(out / "reviewer_B.csv", rb, OUT_COLUMNS)
    ja = {r["case_id"]: r["judgment"] for r in ra}
    jb = {r["case_id"]: r["judgment"] for r in rb}
    dis = [c for c in ja if ja[c] != jb[c]]
    cases = {r["case_id"]: r for r in _read(cases_path)} if cases_path else {}
    q = []
    for c in dis:
        base = {"case_id": c, "judgment_A": ja[c], "judgment_B": jb[c], "final_judgment": "", "adjudicator_id": "", "adjudicator_notes": ""}
        k = cases.get(c, {})
        for col in ("item_type", "field", "context_title", "context_text", "snippet_pred", "snippet_ref_evidence",
                    "predicted_value", "reference_value", "other_reference_events"):
            base[col] = k.get(col, "")
        q.append(base)
    qcols = ["case_id", "item_type", "field", "context_title", "context_text", "snippet_pred", "snippet_ref_evidence",
             "predicted_value", "reference_value", "other_reference_events", "judgment_A", "judgment_B",
             "final_judgment", "adjudicator_id", "adjudicator_notes"]
    _write(out / "adjudication_queue.csv", q, qcols)
    report.update(n_cases=len(ja), n_disagreements=len(dis), raw_agreement=1 - len(dis) / max(len(ja), 1),
                  note="agreement statistics for the paper come from validate_evaluator on the frozen A/B files, before adjudication",
                  sha256_merged={"reviewer_A.csv": sha256(out / "reviewer_A.csv"), "reviewer_B.csv": sha256(out / "reviewer_B.csv")})
    (out / "merge_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def adjudicate(queue_path, merged_dir, out_path) -> dict:
    d = Path(merged_dir)
    ra = {r["case_id"]: r for r in _read(d / "reviewer_A.csv")}
    rb = {r["case_id"]: r for r in _read(d / "reviewer_B.csv")}
    ids = {ra[next(iter(ra))]["reviewer_id"], rb[next(iter(rb))]["reviewer_id"]}
    q = {r["case_id"]: r for r in _read(queue_path)}
    rows, problems, adj_ids = [], [], set()
    for c in ra:
        a, b = ra[c]["judgment"], rb[c]["judgment"]
        if a == b:
            rows.append({"case_id": c, "final_judgment": a, "source": "consensus", "adjudicator_id": ""})
            continue
        r = q.get(c)
        fj = norm_code((r or {}).get("final_judgment"))
        if not fj:
            problems.append(f"{c}: disagreement without a valid final_judgment")
            continue
        aid = (r.get("adjudicator_id") or "").strip()
        if not aid:
            problems.append(f"{c}: adjudicator_id missing")
        adj_ids.add(aid)
        rows.append({"case_id": c, "final_judgment": fj, "source": "adjudicated", "adjudicator_id": aid})
    if len(adj_ids - {""}) > 1:
        problems.append(f"more than one adjudicator id: {sorted(adj_ids)} (use one third person, or record case-by-case consensus explicitly)")
    if adj_ids & ids:
        problems.append("adjudicator must not be reviewer A or B")
    if problems:
        raise MergeError("; ".join(problems[:10]))
    _write(Path(out_path), rows, ["case_id", "final_judgment", "source", "adjudicator_id"])
    return {"n": len(rows), "adjudicated": sum(r["source"] == "adjudicated" for r in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--mapping", required=True)
    m.add_argument("--reviewer-a", required=True)
    m.add_argument("--reviewer-b", required=True)
    m.add_argument("--out-dir", required=True)
    m.add_argument("--cases", help="private review_cases.csv, to put case text into the adjudication queue")
    m.add_argument("--allow-incomplete", action="store_true")
    j = sub.add_parser("adjudicate")
    j.add_argument("--queue", required=True)
    j.add_argument("--merged-dir", required=True)
    j.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "merge":
            r = merge(a.mapping, a.reviewer_a, a.reviewer_b, a.out_dir, a.cases, not a.allow_incomplete)
            print(json.dumps({k: r[k] for k in ("status", "n_cases", "n_disagreements", "raw_agreement")}))
        else:
            print(json.dumps(adjudicate(a.queue, a.merged_dir, a.out)))
    except MergeError as e:
        print("REFUSED:", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
