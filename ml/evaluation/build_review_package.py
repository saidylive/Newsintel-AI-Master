"""Build the blinded ~100-case human-review package for the end-to-end evaluator (B3).

Stratified, seeded sampling of decision items from the REAL run of protocol P3 (corrected relaxed rules) with the
e2e_v2 decision recorded as a shadow. The reviewer file shows NO evaluator decision, rule id or stratum; those live in
a separate private key. NO human judgments are generated here (blank columns only).

PRIVATE outputs (article text!) go to --private-dir; PUBLIC outputs (no article text) go to --public-dir:
    review_cases.csv / review_cases.jsonl / review_key.csv / review_key.json   (private)
    review_sampling_summary.json                                               (public: strata, N_h, n_h, pi_h, seed)

    python -m ml.evaluation.build_review_package --predictions P --silver S --articles 02_cleaned_articles.parquet \
        --private-dir PRIV --public-dir research_reports/preprint_v0.3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from ml.evaluation import e2e_protocols as P
from ml.evaluation import e2e_v2 as V2
from ml.evaluation.evaluator_ablation import salt

# stratum -> (n, description). Strata are DISJOINT: each item belongs to the first matching stratum in PRIORITY order.
DESIGN = [
    ("SR", 8, "spurious relation: predicted comparable relation with no reference counterpart"),
    ("MP", 8, "missing prediction: reference value with no predicted value for the field in the aligned pair"),
    ("RO:R_GEO_DISTRICT", 4, "relaxed-only match (corrected rule R_GEO_DISTRICT)"),
    ("RO:R_GEO_SKEL", 4, "relaxed-only match (corrected rule R_GEO_SKEL)"),
    ("RO:R_CAT_SUBSET", 4, "relaxed-only match (corrected rule R_CAT_SUBSET)"),
    ("RO:R_NUM_REL10", 4, "relaxed-only match (corrected rule R_NUM_REL10)"),
    ("V2R:num", 4, "rejected by corrected P3 but accepted by e2e_v2 relaxed: numeric"),
    ("V2R:cat", 4, "rejected by corrected P3 but accepted by e2e_v2 relaxed: categorical"),
    ("V2R:loc", 4, "rejected by corrected P3 but accepted by e2e_v2 relaxed: location"),
    ("NM", 10, "numerical mismatch: both sides numeric, unequal, rejected by P3 and by e2e_v2"),
    ("BL", 10, "Bangla-English location pair (cross-script), any decision except relaxed/v2-only already stratified"),
    ("RJ", 8, "rejected pair (other fields/locations): both values present, evaluator rejected"),
    ("EX", 12, "exact (strict) match"),
    ("EV9", 8, "ambiguous event alignment: blind alignment and e2e_v2 similarity pick different reference events"),
    ("EV6", 8, "different events within the same article (>=2 reference events), blind alignment agrees with v2"),
]
PRIORITY = [d[0] for d in DESIGN]
BN = re.compile(r"[\u0980-\u09ff]")


def script(s: str) -> str:
    return "bn" if BN.search(s or "") else "latin"


def field_kind(item: dict) -> str:
    f = P.COMPARABLE_REL.get(item["name"], item["name"])
    k = V2.FIELD_KIND.get(f, "cat")
    return "num" if k in ("num", "yield") else k


def stratum_of(it: dict) -> str | None:
    st, kind = it["status"], it["kind"]
    if st == "spurious_relation":
        return "SR"
    if st == "unmatched_ref" and it.get("n_pred") == 0 and it.get("paired"):
        return "MP"
    if st == "relaxed":
        return f"RO:{it['rule']}" if f"RO:{it['rule']}" in PRIORITY else None
    if st == "v2_only_accept":
        return f"V2R:{kind}"
    if st == "paired_reject":
        if kind == "num" and it["pred_val"] is not None and it["ref_val"] is not None:
            return "NM"
        if kind == "loc" and script(it["pred_raw"]) != script(it["ref_raw"]):
            return "BL"
        return "RJ"
    if st == "strict":
        if kind == "loc" and script(it["pred_raw"]) != script(it["ref_raw"]):
            return "BL"
        return "EX"
    return None


def load_context(path: str, ids: list[str]) -> dict[str, dict]:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["article_id", "title", "body"], filters=[("article_id", "in", list(ids))])
    return {r["article_id"]: r for r in t.to_pylist()}


def snippet(body: str, needle: str, w: int = 220) -> str:
    n = str(needle).strip()
    if len(n) < 1 or not body:
        return ""
    i = body.lower().find(n.lower())
    if i < 0:
        return ""
    return body[max(0, i - w): i + len(n) + w].replace("\n", " ")


def event_desc(e: P.Ev) -> str:
    parts = [f"type={e.etype}"]
    for f in ("location", "death_count", "injury_count", "affected_count", "crime_subtype", "disaster_subtype", "vehicles_involved", "crop_name"):
        v = e.fields.get(f)
        if v:
            parts.append(f"{f}={'; '.join(str(x) for x in v[:4])}")
    return " | ".join(parts)[:500]


def build(preds, silver, articles_path: str, private_dir: Path, public_dir: Path, seed: int = 13):
    rng = random.Random(seed)
    refs_by, preds_by = P.prepare(preds, silver)
    P._V2_SHADOW = True
    per, cases = P.run_protocol(P.P3, refs_by, preds_by, collect_cases=True)
    # --- field / relation items ---------------------------------------------------------------------------
    keyed: dict[tuple, dict] = {}
    for c in cases:
        c = dict(c)
        c["kind"] = field_kind(c)
        k = (c["article_id"], c["scope"], c["name"], c["pred_raw"], c["ref_raw"])
        if c["status"] == "v2_only_accept" or k not in keyed:
            keyed[k] = c
        elif keyed[k]["status"] == "paired_reject" and c["status"] != "paired_reject":
            keyed[k] = c
    items = []
    for c in keyed.values():
        s = stratum_of(c)
        if s:
            c["stratum"] = s
            c["item_type"] = {"unmatched_pred": "unpaired", "spurious_relation": "unpaired", "unmatched_ref": "unpaired"}.get(c["status"], "paired")
            items.append(c)
    # --- event items (multi-reference articles) ---------------------------------------------------------------
    ev_items = []
    cfg_v2 = P.replace(P.P3, align_features="v2")
    for aid in sorted(refs_by):
        rs, ps = refs_by[aid], preds_by.get(aid, [])
        if len(rs) < 2 or not ps:
            continue
        pb, _, _ = P.align(ps, rs, P.P3)
        pv, _, _ = P.align(ps, rs, cfg_v2)
        if not pb:
            continue
        i, j = pb[0]
        diff = (pv[0][1] != j) if pv else True
        ev_items.append({"article_id": aid, "scope": "event", "name": "align", "status": "aligned", "rule": "", "kind": "event",
                         "stratum": "EV9" if diff else "EV6", "item_type": "event", "ref_event": rs[j].idx,
                         "pred_raw": event_desc(ps[i]), "ref_raw": event_desc(rs[j]),
                         "other_refs": " || ".join(event_desc(r) for k, r in enumerate(rs) if k != j)[:700]})
    allitems = items + ev_items
    pop: dict[str, list] = defaultdict(list)
    for it in allitems:
        pop[it["stratum"]].append(it)
    chosen, summary = [], []
    for name, n, desc in DESIGN:
        N = len(pop.get(name, []))
        pick = rng.sample(sorted(pop.get(name, []), key=lambda x: (x["article_id"], x["name"], x["pred_raw"], x["ref_raw"])), min(n, N))
        for p in pick:
            p["N_h"], p["n_h"], p["pi"] = N, len(pick), (len(pick) / N if N else None)
        chosen += pick
        summary.append({"stratum": name, "description": desc, "population_N_h": N, "planned_n": n, "sampled_n_h": len(pick),
                        "inclusion_probability": (len(pick) / N if N else None)})
    # --- context ---------------------------------------------------------------------------------------------
    ids = sorted({c["article_id"] for c in chosen})
    ctx = load_context(articles_path, ids)
    ev_text: dict[tuple, str] = {}
    for e in silver:
        sp = e.get("evidence_spans") or []
        ev_text.setdefault((str(e.get("article_id")), int(e.get("event_index") or 0)), " ".join(s.get("text", "") for s in sp[:2] if isinstance(s, dict))[:500])
    sl = salt(private_dir)
    rng.shuffle(chosen)
    review, key = [], []
    for c in chosen:
        cid = "C" + hmac.new(sl, f"{c['article_id']}|{c['scope']}|{c['name']}|{c['pred_raw']}|{c['ref_raw']}".encode(), hashlib.sha256).hexdigest()[:8]
        art = ctx.get(c["article_id"], {})
        body = art.get("body") or ""
        itype = c["item_type"]
        shown = {"paired": "value_pair", "unpaired": "missing_reference" if c["status"] in ("unmatched_pred", "spurious_relation") else "missing_prediction",
                 "event": "event_pair"}[itype]
        row = {"case_id": cid, "article_id": hmac.new(sl, c["article_id"].encode(), hashlib.sha256).hexdigest()[:10], "item_type": shown,
               "field": (c["name"] if c["scope"] != "rel" else "relation:" + c["name"]) if c["scope"] != "event" else "event",
               "context_title": art.get("title") or "", "context_text": (body[:1200]).replace("\r", " "),
               "snippet_pred": snippet(body, c["pred_raw"]) if c["scope"] != "event" else "",
               "snippet_ref_evidence": ev_text.get((c["article_id"], int(c.get("ref_event") or 0)), "") if c["scope"] != "rel" or True else "",
               "predicted_value": c["pred_raw"], "reference_value": c["ref_raw"],
               "other_reference_events": c.get("other_refs", ""),
               "reviewer_id": "", "judgment": "", "secondary_judgment": "", "confidence_1to3": "", "notes": ""}
        review.append(row)
        dec = {"strict": "accept_strict", "relaxed": "accept_relaxed", "paired_reject": "reject", "v2_only_accept": "reject",
               "unmatched_pred": "unpaired_pred", "unmatched_ref": "unpaired_ref", "spurious_relation": "unpaired_pred", "aligned": "aligned"}[c["status"]]
        v2 = ""
        if itype == "paired":
            f = P.COMPARABLE_REL.get(c["name"], c["name"])
            v2 = "accept" if P._v2_accepts(f, c["pred_raw"], c["ref_raw"]) else "reject"
        key.append({"case_id": cid, "article_id": c["article_id"], "stratum": c["stratum"], "scope": c["scope"], "field": c["name"],
                    "item_type": itype, "evaluator_decision_P3": dec, "rule_id": c["rule"], "v2_decision": v2,
                    "N_h": c["N_h"], "n_h": c["n_h"], "inclusion_prob": c["pi"], "pred_norm": c["pred_norm"] if "pred_norm" in c else "",
                    "ref_norm": c["ref_norm"] if "ref_norm" in c else "", "seed": seed})
    private_dir.mkdir(parents=True, exist_ok=True)
    with (private_dir / "review_cases.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(review[0]))
        w.writeheader()
        w.writerows(review)
    with (private_dir / "review_cases.jsonl").open("w", encoding="utf-8") as fh:
        for r in review:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (private_dir / "review_key.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    (private_dir / "review_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    summ = {"status": "RECOMPUTED (real run; sampling frame only -- NO human judgments exist)", "seed": seed, "protocol_for_decisions": "P3_relaxed (corrected rules) + e2e_v2 shadow",
            "n_cases": len(review), "strata": summary, "disjointness": "first matching stratum in the listed order is assigned",
            "n_articles_in_sample": len(ids), "articles_missing_context": len([i for i in ids if i not in ctx]),
            "population_total_items": sum(s["population_N_h"] for s in summary)}
    public_dir.mkdir(parents=True, exist_ok=True)
    (public_dir / "review_sampling_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--silver", required=True)
    ap.add_argument("--articles", required=True)
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-dir", required=True)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    s = build(V2.load_jsonl(a.predictions), V2.load_silver(a.silver), a.articles, Path(a.private_dir), Path(a.public_dir), a.seed)
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
