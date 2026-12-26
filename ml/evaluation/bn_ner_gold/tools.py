"""validate / agreement / finalize for the Bengali news NER gold subset (stdlib + numpy)."""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from ml.evaluation.bn_ner_gold.common import (FORBIDDEN_ID_WORDS, GOLD_PROVENANCE, LABELS, LABEL_SET, bio_errors,
                                              read_conll, read_jsonl, write_json, write_jsonl)
from ml.training._span_metrics import _counts, _prf, spans

def is_excluded(r: dict) -> bool:
    """A sentence an annotator marks unusable (garbled, not Bengali news, truncated): notes start with EXCLUDE: and tags stay empty."""
    return str(r.get("notes") or "").strip().upper().startswith("EXCLUDE:")


ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{1,31}$")


def load_records(path: str | Path) -> list[dict]:
    return read_conll(path) if str(path).endswith((".conll", ".tsv", ".txt")) else read_jsonl(path)


def bad_annotator_id(x) -> str | None:
    if not isinstance(x, str) or not ID_RE.match(x):
        return f"annotator_id {x!r} missing or malformed (use a short human id such as a01)"
    if any(w in x.lower() for w in FORBIDDEN_ID_WORDS):
        return f"annotator_id {x!r} looks like a non-human source"
    return None


def validate(annotations: list[dict], export: list[dict], require_complete: bool = True) -> dict:
    """Token alignment against the blinded export, schema, BIO well-formedness, ids, provenance."""
    ex = {r["sentence_id"]: r for r in export}
    errors, warns = [], []
    seen = collections.Counter(r.get("sentence_id") for r in annotations)
    for sid, c in seen.items():
        if c > 1:
            errors.append(f"{sid}: duplicated {c}x")
    ann_ids, excluded = set(), []
    for r in annotations:
        sid = r.get("sentence_id")
        if sid not in ex:
            errors.append(f"{sid}: not in export")
            continue
        toks, tags = r.get("tokens"), r.get("tags")
        if toks != ex[sid]["tokens"]:
            errors.append(f"{sid}: tokens differ from the export (token alignment)")
            continue
        if not isinstance(tags, list) or len(tags) != len(toks):
            errors.append(f"{sid}: tags length {None if tags is None else len(tags)} != tokens {len(toks)}")
            continue
        if is_excluded(r):
            if any(t for t in tags):
                errors.append(f"{sid}: EXCLUDE sentences must have empty tags")
            excluded.append(sid)
            if "annotator_id" in r and not bad_annotator_id(r["annotator_id"]):
                ann_ids.add(r["annotator_id"])
            continue
        if any((t is None or t == "") for t in tags):
            errors.append(f"{sid}: empty tag(s) (unannotated)")
            continue
        errors += [f"{sid}: {e}" for e in bio_errors(tags)]
        if "annotator_id" in r:
            m = bad_annotator_id(r["annotator_id"])
            if m:
                errors.append(f"{sid}: {m}")
            ann_ids.add(r["annotator_id"])
        else:
            errors.append(f"{sid}: no annotator_id")
        if r.get("label_provenance") != GOLD_PROVENANCE:
            errors.append(f"{sid}: label_provenance must be {GOLD_PROVENANCE!r} (asserts manual labelling), got {r.get('label_provenance')!r}")
    if len(ann_ids) > 1:
        errors.append(f"one file must come from ONE annotator, found ids {sorted(ann_ids)}")
    missing = set(ex) - set(seen)
    if missing:
        (errors if require_complete else warns).append(f"{len(missing)} export sentences not annotated")
    return {"ok": not errors, "n_annotations": len(annotations), "n_export": len(export), "annotator_ids": sorted(ann_ids),
            "n_errors": len(errors), "errors": errors[:200], "warnings": warns, "n_excluded_by_annotator": len(excluded)}


def _pair(a: list[dict], b: list[dict]) -> list[tuple[dict, dict]]:
    bm = {r["sentence_id"]: r for r in b}
    return [(r, bm[r["sentence_id"]]) for r in a if r["sentence_id"] in bm and not is_excluded(r) and not is_excluded(bm[r["sentence_id"]])]


def cohen_kappa(x: list, y: list) -> float | None:
    n = len(x)
    if n == 0:
        return None
    po = sum(1 for p, q in zip(x, y) if p == q) / n
    cx, cy = collections.Counter(x), collections.Counter(y)
    pe = sum(cx[k] * cy.get(k, 0) for k in cx) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def _type_tag(t: str) -> str:
    return "O" if t == "O" else t[2:]


def agreement(a: list[dict], b: list[dict], B: int = 1000, seed: int = 0) -> dict:
    pairs = _pair(a, b)
    if not pairs:
        return {"status": "NO_COMMON_SENTENCES", "n_sentences": 0}
    per = []
    for ra, rb in pairs:
        c = _counts([ra["tags"]], [rb["tags"]])
        per.append({t: tuple(v) for t, v in c.items()})
    types = sorted({t for d in per for t in d})

    def f1_over(idx):
        agg = collections.defaultdict(lambda: [0, 0, 0])
        for i in idx:
            for t, v in per[i].items():
                for j in range(3):
                    agg[t][j] += v[j]
        tp, fp, fn = (sum(v[j] for v in agg.values()) for j in range(3))
        return _prf(tp, fp, fn)[2], agg

    def kappas(idx):
        bio_x = [t for i in idx for t in pairs[i][0]["tags"]]
        bio_y = [t for i in idx for t in pairs[i][1]["tags"]]
        return cohen_kappa(bio_x, bio_y), cohen_kappa([_type_tag(t) for t in bio_x], [_type_tag(t) for t in bio_y])

    n = len(pairs)
    f1, agg = f1_over(range(n))
    k_bio, k_type = kappas(range(n))
    rng = np.random.default_rng(seed)
    bf, bk1, bk2 = [], [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        bf.append(f1_over(idx)[0])
        k1, k2 = kappas(idx)
        bk1.append(k1)
        bk2.append(k2)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None  # noqa: E731
    return {"status": "COMPUTED", "n_sentences": n, "annotator_a": a[0].get("annotator_id"), "annotator_b": b[0].get("annotator_id"),
            "entity_f1_exact": f1, "entity_f1_exact_ci95_sentence_bootstrap": ci(bf),
            "per_type": {t: {"f1": _prf(*agg[t])[2], "n_spans_a": agg[t][0] + agg[t][2], "n_spans_b": agg[t][0] + agg[t][1]} for t in types},
            "token_kappa_bio23": k_bio, "token_kappa_bio23_ci95": ci(bk1),
            "token_kappa_type12": k_type, "token_kappa_type12_ci95": ci(bk2),
            "sentences_identical": sum(1 for ra, rb in pairs if ra["tags"] == rb["tags"]),
            "bootstrap": {"B": B, "seed": seed},
            "note": "F1 is symmetric under exact span+type matching. Token kappa is dominated by O; entity F1 is the primary agreement figure. Report BEFORE adjudication."}


def finalize(a: list[dict], b: list[dict], export: list[dict], adjudication: list[dict] | None = None) -> tuple[list[dict], dict]:
    for name, recs in (("A", a), ("B", b)):
        v = validate(recs, export)
        if not v["ok"]:
            raise ValueError(f"annotator {name} file invalid: {v['errors'][:3]}")
    ia, ib = a[0]["annotator_id"], b[0]["annotator_id"]
    if ia == ib:
        raise ValueError("annotators A and B must be different people (same annotator_id)")
    adj = {r["sentence_id"]: r for r in (adjudication or [])}
    exm = {r["sentence_id"]: r for r in export}
    bm = {r["sentence_id"]: r for r in b}
    out, pending = [], []
    adj_ids = {r.get("adjudicator_id") for r in adj.values()}
    if adj:
        if len(adj_ids) != 1 or bad_annotator_id(next(iter(adj_ids))):
            raise ValueError("adjudication records need one valid human adjudicator_id")
        if next(iter(adj_ids)) in (ia, ib):
            raise ValueError("adjudicator must be a third person (not annotator A or B)")
    for ra in a:
        sid = ra["sentence_id"]
        rb = bm[sid]
        if is_excluded(ra) and is_excluded(rb):
            continue
        if not is_excluded(ra) and not is_excluded(rb) and ra["tags"] == rb["tags"]:
            tags, how, ids = ra["tags"], "agreement", [ia, ib]
        elif sid in adj:
            r = adj[sid]
            if is_excluded(r):
                continue
            e = bio_errors(r["tags"]) if len(r.get("tags", [])) == len(ra["tokens"]) else ["bad length"]
            if e or r.get("tokens", ra["tokens"]) != ra["tokens"] or r.get("label_provenance") != GOLD_PROVENANCE:
                raise ValueError(f"{sid}: invalid adjudication record {e[:2]}")
            tags, how, ids = r["tags"], "adjudicated", [ia, ib, r["adjudicator_id"]]
        else:
            pending.append(sid)
            continue
        out.append({"sentence_id": sid, "tokens": exm[sid]["tokens"], "tags": tags, "label_provenance": GOLD_PROVENANCE,
                    "annotator_ids": ids, "resolution": how})
    if pending:
        raise ValueError(f"{len(pending)} disagreeing sentences have no adjudication: {pending[:5]} ...")
    return out, {"n_dropped_excluded": len(a) - len(out), "n_gold": len(out), "agreement": sum(r["resolution"] == "agreement" for r in out),
                 "adjudicated": sum(r["resolution"] == "adjudicated" for r in out)}


def _disagreements(a, b):
    bm = {r["sentence_id"]: r for r in b}
    return [ra["sentence_id"] for ra in a if ra["sentence_id"] in bm and (is_excluded(ra) != is_excluded(bm[ra["sentence_id"]]) or
                                                                         (not is_excluded(ra) and ra["tags"] != bm[ra["sentence_id"]]["tags"]))]


def main_validate(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.bn_ner_gold validate")
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--report")
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args(argv)
    r = validate(load_records(a.annotations), load_records(a.export), not a.allow_incomplete)
    if a.report:
        write_json(a.report, r)
    print(json.dumps({k: r[k] for k in ("ok", "n_annotations", "n_errors")}), *r["errors"][:10], sep="\n")
    return 0 if r["ok"] else 1


def main_agreement(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.bn_ner_gold agreement")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report")
    ap.add_argument("--disagreement-queue", help="write ids of disagreeing sentences (for the adjudicator)")
    a = ap.parse_args(argv)
    ra, rb = load_records(a.a), load_records(a.b)
    r = agreement(ra, rb, a.bootstrap, a.seed)
    if a.report:
        write_json(a.report, r)
    if a.disagreement_queue:
        write_json(a.disagreement_queue, _disagreements(ra, rb))
    print(json.dumps({k: r.get(k) for k in ("status", "n_sentences", "entity_f1_exact", "token_kappa_bio23", "token_kappa_type12")}))
    return 0


def main_finalize(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.bn_ner_gold finalize")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--adjudication")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        gold, summ = finalize(load_records(a.a), load_records(a.b), load_records(a.export),
                              load_records(a.adjudication) if a.adjudication else None)
    except ValueError as e:
        print("REFUSED:", e)
        return 1
    write_jsonl(a.out, gold)
    print(json.dumps(summ))
    return 0
