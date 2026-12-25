"""Evaluator ablation (B6): individual / cumulative / leave-one-out toggles of the evaluator transformations.

Transformations: unicode normalization, numeric+unit normalization, cross-language value normalization,
gazetteer matching, event alignment, relaxed semantic matching (corrected rules), plus the e2e_v2-only (defect-bearing)
relaxed rules. For every configuration we report headline score deltas AND the number of newly accepted / lost matches
(set difference of matched (article, scope, name, raw-pred, raw-ref) tuples), and sample the newly accepted cases.

    python -m ml.evaluation.evaluator_ablation --predictions P --silver S --out DIR --private-dir PRIV
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import random
import secrets
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from ml.evaluation import e2e_protocols as P
from ml.evaluation import e2e_v2 as V2

BASE = P.ProtoConfig("A0_raw_article_strict", align="article", unicode=False, digits_units=False, xlang=False, gazetteer=False, rules=())
TOGGLES = [("unicode_normalization", {"unicode": True}),
           ("numeric_unit_normalization", {"digits_units": True}),
           ("cross_language_value_normalization", {"xlang": True}),
           ("gazetteer_matching", {"gazetteer": True}),
           ("event_alignment_blind", {"align": "event"}),
           ("relaxed_semantic_matching_corrected", {"rules": P.RULES_CORRECTED})]
FULL = replace(P.P3, name="FULL_corrected_P3")


def salt(private_dir: Path) -> bytes:
    f = private_dir / "hash_salt.txt"
    if not f.exists():
        private_dir.mkdir(parents=True, exist_ok=True)
        f.write_text(secrets.token_hex(16))
    return f.read_text().strip().encode()


def opaque(aid: str, sl: bytes, n: int = 10) -> str:
    return hmac.new(sl, str(aid).encode(), hashlib.sha256).hexdigest()[:n]


def matched_set(cases: list[dict]) -> dict[tuple, dict]:
    out = {}
    for c in cases:
        if c["status"] in ("strict", "relaxed"):
            out[(c["article_id"], c["scope"], c["name"], c["pred_raw"], c["ref_raw"])] = c
    return out


def headline(per: dict[str, Counter]) -> dict:
    tot: Counter = Counter()
    for c in per.values():
        tot.update(c)
    g = lambda k: float(tot.get(k, 0))  # noqa: E731
    tp_h = sum(g(f"f.{f}.tp") for f in P.HEADLINE_FIELDS)
    ref_h = sum(g(f"f.{f}.ref") for f in P.HEADLINE_FIELDS)
    tp_r = sum(g(f"r.{r}.tp") for r in P.COMPARABLE_REL)
    ref_r = sum(g(f"r.{r}.ref") for r in P.COMPARABLE_REL)
    pred_r = sum(g(f"r.{r}.pred") for r in P.COMPARABLE_REL)
    lp, lr, lt = g("f.location.pred"), g("f.location.ref"), g("f.location.tp")
    pl, rl = (lt / lp if lp else float("nan")), (lt / lr if lr else float("nan"))
    conf = {tuple(k[5:].split("|", 1)): v for k, v in tot.items() if k.startswith("conf.")}
    sup = sum(v for (r, _), v in conf.items() if r in P.SUPPORTED)
    ok = sum(v for (r, p), v in conf.items() if r == p and r in P.SUPPORTED)
    rp, rr = (tp_r / pred_r if pred_r else float("nan")), (tp_r / ref_r if ref_r else float("nan"))
    return {"field_match_rate": tp_h / ref_h if ref_h else float("nan"), "field_tp": tp_h, "field_ref": ref_h,
            "relation_f1": 2 * rp * rr / (rp + rr) if rp + rr else float("nan"), "relation_tp": tp_r,
            "location_f1": 2 * pl * rl / (pl + rl) if pl + rl else float("nan"), "location_tp": lt,
            "type_acc_aligned_supported": ok / sup if sup else float("nan"),
            "event_recall": g("ev.matched") / g("ev.ref") if g("ev.ref") else float("nan"),
            "rule_accepts": {k: v for k, v in tot.items() if k.startswith("rule.") and k.endswith(".all")}}


def run_cfg(cfg, refs_by, preds_by):
    P._V2_SHADOW = False
    per, cases = P.run_protocol(cfg, refs_by, preds_by, collect_cases=True)
    return headline(per), matched_set(cases)


_CANON = {v for voc in V2._VOCAB.values() for v in voc.values()}


def _safe_tokens(norm: str) -> str:
    """Publish only canonical vocabulary tokens; any free-text token (may be article text) is masked."""
    return "|".join(t if t in _CANON else "[free-text]" for t in str(norm).split("|"))


def public_view(c: dict, sl: bytes) -> dict:
    scope, name = c["scope"], c["name"]
    kind = V2.FIELD_KIND.get(V2.COMPARABLE_REL.get(name, name), "cat")
    if kind == "loc":
        g = P.strict_geo().g

        def lab(ent):
            if not ent:
                return "[unresolved]"
            a1, a2 = ent[1], (ent[2] if len(ent) > 2 else "")
            return (g.adm2_name.get((a1, a2)) if a2 else g.adm1_name.get(a1)) or "[gazetteer]"
        pn, rn = lab(c["pred_loc"]), lab(c["ref_loc"])
    elif kind in ("num", "yield"):
        pn, rn = c["pred_val"], c["ref_val"]
    else:
        pn, rn = _safe_tokens(c["pred_norm"]), _safe_tokens(c["ref_norm"])
    return {"article_hash": opaque(c["article_id"], sl), "scope": scope, "name": name, "status": c["status"],
            "rule": c["rule"], "pred_norm": pn, "ref_norm": rn}


def stratified(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for it in items:
        by[(it["scope"], it["name"], it["rule"] or it["status"])].append(it)
    keys = sorted(by)
    out, i = [], 0
    pools = {k: rng.sample(v, len(v)) for k, v in by.items()}
    while len(out) < n and any(pools.values()):
        k = keys[i % len(keys)]
        if pools[k]:
            out.append(pools[k].pop())
        i += 1
    return out


def run_ablation(preds, silver, private_dir: Path, out_dir: Path, seed: int = 13, per_sample: int = 40):
    refs_by, preds_by = P.prepare(preds, silver)
    sl = salt(private_dir)
    rng = random.Random(seed)
    rows, pub_samples, priv_samples = [], [], []
    cache: dict[str, tuple] = {}

    def get(cfg):
        if cfg.name not in cache:
            cache[cfg.name] = run_cfg(cfg, refs_by, preds_by)
        return cache[cfg.name]

    def emit(kind, name, cfg, ref_cfg, note=""):
        h, s = get(cfg)
        h0, s0 = get(ref_cfg)
        new, lost = set(s) - set(s0), set(s0) - set(s)
        row = {"series": kind, "step": name, "vs": ref_cfg.name, **{k: h[k] for k in ("field_match_rate", "relation_f1", "location_f1", "type_acc_aligned_supported", "event_recall")},
               **{f"d_{k}": h[k] - h0[k] for k in ("field_match_rate", "relation_f1", "location_f1", "type_acc_aligned_supported", "event_recall")},
               "matches_total": len(s), "newly_accepted": len(new), "lost": len(lost), "note": note}
        rows.append(row)
        if new:
            items = [s[k] for k in new]
            for c in stratified(items, per_sample, rng):
                pub_samples.append({"series": kind, "step": name, **public_view(c, sl)})
                priv_samples.append({"series": kind, "step": name, "article_id": c["article_id"], "scope": c["scope"], "name": c["name"],
                                     "status": c["status"], "rule": c["rule"], "pred_raw": c["pred_raw"], "ref_raw": c["ref_raw"]})

    base = replace(BASE)
    # individual: base + one transformation
    for nm, kw in TOGGLES:
        emit("individual_vs_base", nm, replace(base, name=f"IND_{nm}", **kw), base)
    # cumulative
    prev, cum_kw = base, {}
    for nm, kw in TOGGLES:
        cum_kw.update(kw)
        cur = replace(base, name=f"CUM_{nm}", **cum_kw)
        emit("cumulative", "+" + nm, cur, prev)
        prev = cur
    v2rules = replace(prev, name="CUM_+v2_only_defective_rules", rules=P.RULE_ORDER, num_tol_min_ref=0.0, geo_dedupe=True,
                      v2_numeric_parse=True, align_features="v2")
    emit("cumulative", "+e2e_v2_compat_rules_parse_dedupe_oracle_alignment", v2rules, prev,
         "re-enables R_NUM_V2TOL, R_CAT_OVERLAP_V2, R_GEO_AMBIG, R_GEO_V2LEGACY, v2 first-number parse, geo dedupe, v2 alignment similarity")
    # leave-one-out from full corrected P3
    full = replace(FULL)
    loo = [("minus_unicode", {"unicode": False}), ("minus_numeric_unit", {"digits_units": False}), ("minus_cross_language", {"xlang": False}),
           ("minus_gazetteer", {"gazetteer": False}), ("minus_event_alignment(article_level)", {"align": "article"}), ("minus_relaxed_rules", {"rules": ()})]
    for nm, kw in loo:
        emit("leave_one_out_from_P3", nm, replace(full, name=f"LOO_{nm}", **kw), full)
    # each relaxed rule alone on top of P2 strict
    p2 = replace(P.P2, name="P2_ref")
    for rule in P.RULE_ORDER:
        kw = {"rules": (rule,)}
        if rule in ("R_NUM_V2TOL",):
            kw["num_tol_min_ref"] = 0.0
        emit("single_relaxed_rule_on_P2", rule, replace(p2, name=f"RULE_{rule}", **kw), p2, P.RULE_DOC[rule])
    # alignment similarity variant
    emit("alignment_variant_on_P2", "v2_similarity_uses_scored_values(oracle-like)", replace(p2, name="P2_v2align", align_features="v2"), p2,
         "v2 _sim picks the reference using location/count agreement -> circular with the scored fields")
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (out_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    for fn, data in (("ablation_newly_accepted_sample_PUBLIC.csv", pub_samples),):
        with (out_dir / fn).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pub_samples[0]) if pub_samples else ["series"])
            w.writeheader()
            w.writerows(pub_samples)
    private_dir.mkdir(parents=True, exist_ok=True)
    with (private_dir / "ablation_newly_accepted_sample_PRIVATE.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(priv_samples[0]) if priv_samples else ["series"])
        w.writeheader()
        w.writerows(priv_samples)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--silver", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    rows = run_ablation(V2.load_jsonl(a.predictions), V2.load_silver(a.silver), Path(a.private_dir), Path(a.out), a.seed)
    for r in rows:
        print(f'{r["series"][:22]:22s} {r["step"][:44]:44s} F={r["field_match_rate"]:.3f} R={r["relation_f1"]:.3f} L={r["location_f1"]:.3f} +{r["newly_accepted"]} -{r["lost"]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
