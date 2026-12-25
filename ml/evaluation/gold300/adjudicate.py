"""Adjudication workflow: disagreement queue -> third-annotator decisions -> gold file.

`queue`: articles annotated by both A and B whose annotations differ in any
compared field go to a JSONL queue (both annotations side by side, no silver /
stratum / pool info). `merge`: agreed articles pass through unchanged
(adjudicated=false); disagreed ones need a validated adjudicator record carrying
a full annotation. Unresolved articles are excluded and reported (never auto-filled).
Every gold row carries label_provenance = "human_gold".
"""
from __future__ import annotations

from typing import Any

from ml.evaluation.gold300.common import (
    COUNT_FIELDS, GOLD_PROVENANCE, SCHEMA_VERSION, read_records,
)
from ml.evaluation.gold300.validate import validate_annotation

ANN_FIELDS = ("event_present", "event_types", "location", "event_date", "counts",
              "evidence_spans", "entities", "relations", "notes")


def _norm(ann: dict[str, Any]) -> dict[str, Any]:
    ents = ann.get("entities") or []
    rels = set()
    for r in ann.get("relations") or []:
        try:
            h, t = ents[r["head"]], ents[r["tail"]]
            rels.add((h["start"], h["end"], r["relation"], t["start"], t["end"]))
        except (KeyError, IndexError, TypeError):
            rels.add(("invalid", repr(r)))
    loc = ann.get("location")
    out = {
        "event_present": ann.get("event_present"),
        "event_types": frozenset(ann.get("event_types") or []),
        "location": loc.strip() if isinstance(loc, str) else loc,
        "event_date": ann.get("event_date"),
        "evidence_spans": frozenset((s["start"], s["end"], s.get("event_type"))
                                    for s in ann.get("evidence_spans") or []),
        "entities": frozenset((s["start"], s["end"], s.get("type")) for s in ents),
        "relations": frozenset(rels),
    }
    for f in COUNT_FIELDS:
        out[f] = (ann.get("counts") or {}).get(f)
    return out


def disagreement_fields(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    na, nb = _norm(a), _norm(b)
    return sorted(k for k in na if na[k] != nb[k])


def _by_article(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        if r["article_id"] in out:
            raise ValueError(f"duplicate annotation for {r['article_id']} by {r.get('annotator_id')}")
        out[r["article_id"]] = r
    return out


def build_queue(a_rows: list[dict], b_rows: list[dict], articles: dict[str, dict]) -> dict[str, Any]:
    A, B = _by_article(a_rows), _by_article(b_rows)
    if {r.get("annotator_id") for r in a_rows} & {r.get("annotator_id") for r in b_rows}:
        raise ValueError("A and B files share an annotator_id; need two distinct annotators")
    queue, agreed = [], 0
    for aid in sorted(set(A) & set(B)):
        diff = disagreement_fields(A[aid], B[aid])
        if not diff:
            agreed += 1
            continue
        art = articles[aid]
        queue.append({"article_id": aid, "title": art["title"], "body": art["body"],
                      "language": art["language"], "disagreement_fields": diff,
                      "annotation_a": A[aid], "annotation_b": B[aid],
                      "adjudication": None})  # adjudicator fills: full annotation + adjudicator_id
    return {"queue": queue, "n_both": len(set(A) & set(B)), "n_agreed": agreed,
            "n_queued": len(queue), "n_only_one_annotator": len(set(A) ^ set(B))}


def merge_gold(a_rows: list[dict], b_rows: list[dict], decisions: list[dict],
               articles: dict[str, dict], allow_pending: bool = False) -> dict[str, Any]:
    A, B = _by_article(a_rows), _by_article(b_rows)
    D = _by_article(decisions)
    gold, pending, invalid = [], [], []
    for aid in sorted(set(A) & set(B)):
        art = articles[aid]
        a, b = A[aid], B[aid]
        for who in (a, b):
            errs = [i for i in validate_annotation(who, art) if i.severity == "error"]
            if errs:
                invalid.append({"article_id": aid, "annotator_id": who.get("annotator_id"),
                                "errors": [i.code for i in errs]})
        diff = disagreement_fields(a, b)
        base = {"article_id": aid, "title": art["title"], "body": art["body"],
                "language": art["language"], "label_provenance": GOLD_PROVENANCE,
                "schema_version": SCHEMA_VERSION,
                "annotator_ids": sorted([a["annotator_id"], b["annotator_id"]]),
                "disagreement_fields": diff}
        if not diff:
            final, adj = a, None
        else:
            adj = D.get(aid)
            if adj is None:
                pending.append(aid)
                continue
            if adj.get("adjudicator_id") in (a["annotator_id"], b["annotator_id"]) or not adj.get("adjudicator_id"):
                invalid.append({"article_id": aid, "errors": ["adjudicator_not_independent"]})
                continue
            errs = [i for i in validate_annotation({**adj, "annotator_id": adj["adjudicator_id"]}, art)
                    if i.severity == "error"]
            if errs:
                invalid.append({"article_id": aid, "annotator_id": adj["adjudicator_id"],
                                "errors": [i.code for i in errs]})
                continue
            final = adj
        gold.append({**base, **{k: final.get(k) for k in ANN_FIELDS},
                     "adjudicated": adj is not None,
                     "adjudicator_id": adj["adjudicator_id"] if adj else None})
    if (pending or invalid) and not allow_pending:
        raise ValueError(f"cannot merge: {len(pending):,} pending, {len(invalid):,} invalid "
                         f"(first pending: {pending[:3]}, first invalid: {invalid[:3]})")
    bad = {i["article_id"] for i in invalid}
    gold = [g for g in gold if g["article_id"] not in bad]
    return {"gold": gold, "pending": pending, "invalid": invalid,
            "n_adjudicated": sum(g["adjudicated"] for g in gold)}


def load_articles(export_path: str) -> dict[str, dict]:
    return {a["article_id"]: a for a in read_records(export_path)}
