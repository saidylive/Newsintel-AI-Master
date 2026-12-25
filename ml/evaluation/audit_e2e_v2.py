"""Quantitative audit of ``e2e_v2`` relaxed-only acceptances and meaning-changing normalization rules.

Re-uses e2e_v2's own functions (alignment, keys, ``_match``) unchanged, replays its one-to-one greedy matching and
records every pair accepted ONLY by the relaxed variant, then classifies it by the rule that must have fired.
Classification is descriptive ("rule category"); nothing here claims a pair is an error -- that needs human review
(``validate_evaluator.py``). Public output = aggregate counts only; ids / raw values go to ``--private-dir``.

    python -m ml.evaluation.audit_e2e_v2 --predictions P.jsonl --silver DIR --out audit.json --private-dir PRIV
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from ml.evaluation import e2e_v2 as V2
from ml.evaluation import e2e_protocols as P

STOP = P._STOPTOK


def v2_trace(text: str) -> dict:
    """Which path e2e_v2.GeoIndex.resolve took for ``text`` (first successful candidate per segment)."""
    g = V2.get_geo()
    paths = []
    t = unicodedata.normalize("NFC", str(text))
    for seg in re.split(r"[,;/()\-–—:|]+|\s+বা\s+", t):
        seg = seg.strip()
        if not seg:
            continue
        words = [w for w in seg.split() if V2.norm_text(w) not in V2._GEO_STOP]
        for ci, cand in enumerate(dict.fromkeys(c for c in [" ".join(words), seg, *words] if c)):
            variants = []
            for v in V2._strip_bn_suffix(cand):
                variants += [V2._BN_PLACE_MAP.get(v, v)] if v in V2._BN_PLACE_MAP else [v]
            done = False
            for v in variants:
                found = g._lookup(v, allow_skel=len(v) >= 4)
                if found:
                    hits = g.name_idx.get(V2._geo_key(v), [])
                    paths.append({"cand": "whole" if ci == 0 else ("segment" if ci == 1 else "word"),
                                  "via": "name" if hits else "skeleton", "n_found": len({f for f in found if f[1]}) or len(found),
                                  "multiword_seg": len(words) > 1})
                    done = True
                    break
            if done:
                break
    return {"paths": paths}


def greedy_pairs(preds: list, refs: list, field: str, relaxed: bool) -> list[tuple[int, int]]:
    used, out = set(), []
    for ri, r in enumerate(refs):
        for pi, p in enumerate(preds):
            if pi not in used and V2._match(field, p, r, relaxed):
                used.add(pi)
                out.append((pi, ri))
                break
    return out


def classify(field: str, a_raw: str, b_raw: str, a_key, b_key) -> str:
    kind = V2.FIELD_KIND.get(field, "cat")
    if a_key[0] == "num":
        x, y = a_key[1], b_key[1]
        if x is None or y is None:
            return "num:unparsed"
        d = abs(x - y)
        if field == "yield_value":
            return "num:yield_rel10"
        if d <= 0.1 * abs(y):
            return "num:rel10" + ("" if abs(y) >= 20 else "_ref_lt20")
        return "num:abs1_only_ref_lt10" if abs(y) < 10 else "num:abs1_only_other"
    if a_key[0] == "cat":
        ta, tb = a_key[1], b_key[1]
        sh = ta & tb
        if sh and sh <= STOP:
            return "cat:overlap_stop_tokens_only"
        if ta < tb or tb < ta:
            return "cat:subset_hypernym"
        return "cat:partial_overlap_not_subset"
    if a_key[0] == "loc":
        ra, rb = v2_trace(a_raw), v2_trace(b_raw)
        both = ra["paths"] + rb["paths"]
        if any(p["n_found"] > 1 for p in both):
            return "loc:ambiguous_multi_candidate"
        if any(p["via"] == "skeleton" for p in both):
            return "loc:skeleton"
        if any(p["cand"] == "word" for p in both):
            return "loc:single_word_fallback"
        ka, kb = P.strict_geo().key(a_raw, P.P3), P.strict_geo().key(b_raw, P.P3)
        if any(len(k.cands) > 1 for k in ka + kb):
            return "loc:ambiguous_multi_candidate"
        return "loc:resolved_same_district_or_entity_names_differ"
    return "other"


def run(preds_raw: list[dict], silver: list[dict], max_priv: int = 40, seed: int = 13):
    cfg = V2.ScoreConfig()
    refs_by, preds_by = defaultdict(list), defaultdict(list)
    for ev in silver:
        if ev.get("article_id"):
            refs_by[str(ev["article_id"])].append(V2.build_ref(ev))
    for p in preds_raw:
        if p.get("article_id"):
            preds_by[str(p["article_id"])].append(V2.build_pred(p))
    agg = Counter()
    per_class_total = Counter()
    private: dict[str, list] = defaultdict(list)
    exact_counts = Counter()
    for aid in sorted(refs_by):
        refs, ps = refs_by[aid], preds_by.get(aid, [])
        pairs, _, _ = V2.align_article(ps, refs, cfg)
        for i, j, _s in pairs:
            p, r = ps[i], refs[j]
            for scope in ("field", "rel"):
                items = []
                if scope == "field":
                    for f in sorted(V2.PREDICTABLE):
                        items.append((f, f, V2._fields_of(p.fields, f, cfg), V2._fields_of(r.fields, f, cfg, hint=True), p.fields.get(f, []), r.fields.get(f, [])))
                else:
                    by: dict[str, list] = defaultdict(list)
                    for rel, tail in p.rels:
                        if rel in V2.COMPARABLE_REL and tail is not None:
                            by[rel].append(V2._key(V2.COMPARABLE_REL[rel], tail, True))
                    for rel, f in V2.COMPARABLE_REL.items():
                        pk = V2._dedupe(by.get(rel, []), f)
                        items.append((f"REL:{rel}", f, pk, V2._fields_of(r.fields, f, cfg, hint=True), None, r.fields.get(f, [])))
                for name, f, pk, rk, _p_raw, _r_raw in items:
                    ex = greedy_pairs(pk, rk, f, False)
                    rl = greedy_pairs(pk, rk, f, True)
                    exact_counts[f"{scope}:{name}:exact_tp"] += len(ex)
                    exact_counts[f"{scope}:{name}:relaxed_tp"] += len(rl)
                    for pi, ri in rl:
                        if V2._match(f, pk[pi], rk[ri], False):
                            continue
                        a_raw = pk[pi][-1] if pk[pi][0] != "loc" else pk[pi][1]
                        b_raw = rk[ri][-1] if rk[ri][0] != "loc" else rk[ri][1]
                        # raw strings for the geo trace: recover from the original value lists
                        a_src = next((v for v in (p.fields.get(f, []) if scope == "field" else [t for rl_, t in p.rels if V2.COMPARABLE_REL.get(rl_) == f]) if V2._key(f, v, True) == pk[pi]), a_raw)
                        b_src = next((v for v in r.fields.get(f, []) + r.fields.get("location_hint", []) if V2._key(f, v, True) == rk[ri]), b_raw)
                        cls = classify(f, str(a_src), str(b_src), pk[pi], rk[ri])
                        agg[f"{scope}|{name}|{cls}"] += 1
                        agg[f"{scope}|ALL|{cls}"] += 1
                        agg[f"{scope}|ALL|TOTAL"] += 1
                        private[cls].append({"article_id": aid, "scope": scope, "name": name, "class": cls,
                                             "pred_raw": str(a_src), "ref_raw": str(b_src)})
    rng = random.Random(seed)
    sample = {k: rng.sample(v, min(max_priv, len(v))) for k, v in sorted(private.items())}
    return agg, exact_counts, sample


def normalization_probes(preds_raw: list[dict], silver: list[dict]) -> dict:
    """Counts of values on which a v2 normalization rule changes the number/meaning relative to the strict alternative."""
    out: dict = {}
    cfg = P.P2
    # numeric parse differences on predicted count-like values
    diff = Counter()
    for p in preds_raw:
        for k in ("deaths", "injuries", "affected"):
            v = (p.get("attributes") or {}).get(k)
            for x in (v if isinstance(v, list) else [v]):
                if x is None or isinstance(x, (int, float)):
                    continue
                a, b = V2.parse_number(x), P.parse_number_strict(x, cfg)
                diff["pred_str_count_values"] += 1
                if a is not None and b is None:
                    diff["v2_parses_strict_rejects"] += 1
                    if P._AGE_OR_NONCOUNT.search(str(x)):
                        diff["rejected_age_or_measure_suffix"] += 1
                    else:
                        diff["rejected_multi_number_or_other"] += 1
                elif a is not None and b is not None and a != b:
                    diff["different_value"] += 1
    out["numeric_parse"] = dict(diff)
    # 'a'/'an' → 1
    out["number_word_a_an"] = sum(1 for p in preds_raw for v in [(p.get("attributes") or {}).get("deaths")] if isinstance(v, str) and re.match(r"^(a|an)\b", v.strip().lower()))
    # zero vs null in reference
    z = Counter()
    for ev in silver:
        for f in ("death_count", "injury_count", "affected_count"):
            v = ev.get(f)
            if v is None:
                z[f"{f}_null"] += 1
            elif v == 0:
                z[f"{f}_zero"] += 1
    out["reference_zero_vs_null"] = dict(z)
    pz = Counter()
    for p in preds_raw:
        a = p.get("attributes") or {}
        for k in ("deaths", "injuries", "affected"):
            if k in a and a[k] == 0:
                pz[k + "_pred_zero"] += 1
    out["prediction_zero"] = dict(pz)
    # unicode normalization effects
    uni = Counter()
    for p in preds_raw:
        for loc in p.get("locations") or []:
            s = str(loc)
            uni["pred_locations"] += 1
            if any(c in s for c in "\u200c\u200d"):
                uni["contains_zwj_zwnj"] += 1
            if unicodedata.normalize("NFC", s) != s:
                uni["not_nfc"] += 1
            if unicodedata.normalize("NFKC", s) != unicodedata.normalize("NFC", s):
                uni["nfkc_differs_from_nfc"] += 1
    for ev in silver:
        s = str(ev.get("location_text") or "")
        if s:
            uni["ref_locations"] += 1
            if any(c in s for c in "\u200c\u200d"):
                uni["ref_contains_zwj_zwnj"] += 1
            if unicodedata.normalize("NFC", s) != s:
                uni["ref_not_nfc"] += 1
    out["unicode"] = dict(uni)
    # vocab many-to-one into 'other' and ambiguous-geo prevalence
    vm = Counter()
    for fld, key in (("crime_type", "crime_subtype"), ("disaster_type", "disaster_subtype")):
        for p in preds_raw:
            v = (p.get("attributes") or {}).get(fld)
            for x in (v if isinstance(v, list) else [v]):
                if x is not None and V2.canon_terms(key, x) == frozenset({"other"}) and V2.norm_text(x) != "other":
                    vm[f"pred_{fld}_mapped_to_other"] += 1
    out["vocab_to_other"] = dict(vm)
    g = Counter()
    sg = P.strict_geo()
    seen = set()
    for p in preds_raw:
        for loc in p.get("locations") or []:
            if loc in seen:
                continue
            seen.add(loc)
            keys = sg.key(loc, P.P3)
            for k in keys:
                g["pred_location_segments_distinct"] += 1
                if k.cands and len(k.cands) > 1:
                    g["ambiguous_name_multi_district"] += 1
                elif k.cands:
                    g["resolved_unique"] += 1
                else:
                    g["unresolved"] += 1
            tr = v2_trace(loc)["paths"]
            if any(t["cand"] == "word" for t in tr):
                g["v2_resolved_via_single_word_fallback"] += 1
            if any(t["via"] == "skeleton" for t in tr):
                g["v2_resolved_via_skeleton"] += 1
            if any(t["n_found"] > 1 for t in tr):
                g["v2_multi_candidate_resolution"] += 1
    out["gazetteer_prediction_locations"] = dict(g)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--silver", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--private-dir", default=None)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    preds, silver = V2.load_jsonl(a.predictions), V2.load_silver(a.silver)
    agg, exact, sample = run(preds, silver, seed=a.seed)
    res = {"status": "RECOMPUTED (real data); counts describe rule categories, NOT verified errors",
           "relaxed_only_by_class": {k.split("|", 2)[2]: v for k, v in sorted(agg.items()) if k.startswith("field|ALL|")},
           "relaxed_only_relations_by_class": {k.split("|", 2)[2]: v for k, v in sorted(agg.items()) if k.startswith("rel|ALL|")},
           "relaxed_only_by_field_class": {k: v for k, v in sorted(agg.items()) if k.startswith("field|") and "|ALL|" not in k},
           "tp_exact_vs_relaxed": {k: v for k, v in sorted(exact.items()) if k.startswith("field:")},
           "normalization_probes": normalization_probes(preds, silver)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.private_dir:
        pd_ = Path(a.private_dir)
        pd_.mkdir(parents=True, exist_ok=True)
        with (pd_ / "v2_relaxed_only_samples.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["article_id", "scope", "name", "class", "pred_raw", "ref_raw"])
            w.writeheader()
            for v in sample.values():
                w.writerows(v)
    print(json.dumps({k: res[k] for k in ("relaxed_only_by_class", "relaxed_only_relations_by_class")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
