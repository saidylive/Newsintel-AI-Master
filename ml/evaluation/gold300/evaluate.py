"""Score predictions against a HUMAN gold file (refuses anything else).

Headline block: accident/disaster/crime only, over the "headline subset" = gold
articles that are not crop_report-only (PROPOSED rule: the classifier cannot
predict crop_report, so crop-only articles would be unfair negatives). crop_report
is scored in its own block over ALL gold articles and never enters macro/micro.
Predictions: {article_id, event_types|event_present, evidence_spans[{start,end,event_type?}],
location, counts}. A gold article with no prediction row is scored as an empty
prediction and counted in ``n_missing_predictions``.
"""
from __future__ import annotations

import unicodedata
from collections import defaultdict
from typing import Any

import numpy as np

from ml.evaluation.gold300.common import (
    COUNT_FIELDS, EXTENSION_TYPES, GOLD_PROVENANCE, SUPPORTED_TYPES, read_records,
)

PRF_KEYS = (["det_headline"] + [f"type_{t}" for t in SUPPORTED_TYPES]
            + ["evid_exact_headline", "evid_overlap_headline",
               "crop_det", "crop_evid_exact", "crop_evid_overlap"])
ACC_KEYS = ["location_headline"] + [f"count_{c}_headline" for c in COUNT_FIELDS]
KEYS = PRF_KEYS + ACC_KEYS
KI = {k: i for i, k in enumerate(KEYS)}


class GoldProvenanceError(SystemExit):
    pass


def require_human_gold(gold: list[dict]) -> None:
    if not gold:
        raise GoldProvenanceError("refusing to evaluate: gold file is empty")
    bad = [g.get("article_id") for g in gold if g.get("label_provenance") != GOLD_PROVENANCE]
    if bad:
        raise GoldProvenanceError(
            f"refusing to evaluate: {len(bad):,} of {len(gold):,} gold rows have "
            f"label_provenance != {GOLD_PROVENANCE!r} (first: {bad[:3]}). "
            "Silver/LLM/rule labels are not gold.")


def _nt(s: Any) -> Any:
    return unicodedata.normalize("NFC", s).strip().casefold() if isinstance(s, str) else s


def _span_prf(g: list[tuple], p: list[tuple], overlap: bool) -> tuple[int, int, int]:
    used, tp = set(), 0
    for s in sorted(g):
        for j, t in enumerate(sorted(p)):
            if j not in used and ((s[0] < t[1] and t[0] < s[1]) if overlap else s == t):
                used.add(j)
                tp += 1
                break
    return tp, len(p) - tp, len(g) - tp


def _prf(g: bool, p: bool) -> tuple[int, int, int]:
    return int(g and p), int(p and not g), int(g and not p)


def article_vector(g: dict, p: dict | None) -> tuple[np.ndarray, bool]:
    """-> (len(KEYS) x 3 array, in_headline_subset)."""
    v = np.zeros((len(KEYS), 3), dtype=np.int64)
    p = p or {}
    gt = set(g.get("event_types") or [])
    ptypes = p.get("event_types")
    if ptypes is None:
        ptypes = []
    pt = set(ptypes)
    in_head = (not gt) or bool(gt & set(SUPPORTED_TYPES))
    if in_head:
        v[KI["det_headline"]] = _prf(bool(gt & set(SUPPORTED_TYPES)), bool(pt & set(SUPPORTED_TYPES)))
        for t in SUPPORTED_TYPES:
            v[KI[f"type_{t}"]] = _prf(t in gt, t in pt)
        gs = [(s["start"], s["end"]) for s in g.get("evidence_spans") or []
              if s.get("event_type") in SUPPORTED_TYPES]
        ps = [(s["start"], s["end"]) for s in p.get("evidence_spans") or []
              if s.get("event_type") in SUPPORTED_TYPES or s.get("event_type") is None]
        v[KI["evid_exact_headline"]] = _span_prf(gs, ps, False)
        v[KI["evid_overlap_headline"]] = _span_prf(gs, ps, True)
        if g.get("location") is not None:
            v[KI["location_headline"]] = (int(_nt(g["location"]) == _nt(p.get("location"))), 1, 0)
        for c in COUNT_FIELDS:
            gv = (g.get("counts") or {}).get(c)
            if gv is not None:
                v[KI[f"count_{c}_headline"]] = (int(gv == (p.get("counts") or {}).get(c)), 1, 0)
    # crop_report extension track: all gold articles
    v[KI["crop_det"]] = _prf("crop_report" in gt, "crop_report" in pt)
    gs = [(s["start"], s["end"]) for s in g.get("evidence_spans") or []
          if s.get("event_type") in EXTENSION_TYPES]
    ps = [(s["start"], s["end"]) for s in p.get("evidence_spans") or []
          if s.get("event_type") in EXTENSION_TYPES]
    v[KI["crop_evid_exact"]] = _span_prf(gs, ps, False)
    v[KI["crop_evid_overlap"]] = _span_prf(gs, ps, True)
    return v, in_head


def _f(tp: int, fp: int, fn: int) -> dict[str, Any]:
    pr = tp / (tp + fp) if tp + fp else None
    rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": pr, "recall": rc, "f1": f1, "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "denominator_precision": int(tp + fp), "denominator_recall": int(tp + fn)}


def _scalars(S: np.ndarray) -> dict[str, float | None]:
    """Headline scalars from the summed (len(KEYS) x 3) matrix."""
    out: dict[str, float | None] = {}
    out["det_f1"] = _f(*S[KI["det_headline"]])["f1"]
    per = [_f(*S[KI[f"type_{t}"]])["f1"] for t in SUPPORTED_TYPES]
    per = [x for x in per if x is not None]
    out["type_macro_f1"] = float(np.mean(per)) if per else None
    out["type_micro_f1"] = _f(*S[[KI[f"type_{t}"] for t in SUPPORTED_TYPES]].sum(0))["f1"]
    out["evid_exact_f1"] = _f(*S[KI["evid_exact_headline"]])["f1"]
    out["evid_overlap_f1"] = _f(*S[KI["evid_overlap_headline"]])["f1"]
    c, t = S[KI["location_headline"]][0], S[KI["location_headline"]][1]
    out["location_acc"] = float(c / t) if t else None
    out["crop_report_det_f1"] = _f(*S[KI["crop_det"]])["f1"]
    return out


def summarize(V: np.ndarray, in_head: np.ndarray, B: int, seed: int) -> dict[str, Any]:
    n = len(V)
    S = V.sum(0) if n else np.zeros((len(KEYS), 3), dtype=np.int64)
    res: dict[str, Any] = {"n_articles": int(n), "n_headline_articles": int(in_head.sum()),
                           "n_excluded_crop_report_only": int(n - in_head.sum())}
    head = {"event_detection": _f(*S[KI["det_headline"]]),
            "event_type_per_label": {t: _f(*S[KI[f"type_{t}"]]) for t in SUPPORTED_TYPES},
            "event_type_micro": _f(*S[[KI[f"type_{t}"] for t in SUPPORTED_TYPES]].sum(0)),
            "event_type_macro_f1": _scalars(S)["type_macro_f1"],
            "evidence_exact": _f(*S[KI["evid_exact_headline"]]),
            "evidence_overlap": _f(*S[KI["evid_overlap_headline"]]),
            "location_accuracy": {"correct": int(S[KI["location_headline"]][0]),
                                  "denominator_gold_with_location": int(S[KI["location_headline"]][1])},
            "count_exact_match": {c: {"correct": int(S[KI[f"count_{c}_headline"]][0]),
                                      "denominator_gold_non_null": int(S[KI[f"count_{c}_headline"]][1])}
                                  for c in COUNT_FIELDS}}
    res["headline_accident_disaster_crime"] = head
    res["extension_crop_report_SEPARATE"] = {
        "detection": _f(*S[KI["crop_det"]]),
        "evidence_exact": _f(*S[KI["crop_evid_exact"]]),
        "evidence_overlap": _f(*S[KI["crop_evid_overlap"]]),
        "note": "crop_report is not predicted by the current classifier; never pooled with headline"}
    if n >= 2 and B > 0:
        rng = np.random.default_rng(seed)
        draws = [_scalars(V[rng.integers(0, n, n)].sum(0)) for _ in range(B)]
        res["bootstrap_ci95"] = {}
        for k in draws[0]:
            xs = sorted(d[k] for d in draws if d[k] is not None)
            res["bootstrap_ci95"][k] = ([xs[int(.025 * len(xs))], xs[min(len(xs) - 1, int(.975 * len(xs)))]]
                                        if len(xs) >= max(10, B // 2) else [None, None])
        res["bootstrap_B"] = B
    return res


def evaluate(gold: list[dict], preds: list[dict], key: dict[str, dict] | None = None,
             B: int = 1000, seed: int = 0) -> dict[str, Any]:
    require_human_gold(gold)
    P = {p["article_id"]: p for p in preds}
    vecs, heads, meta = [], [], []
    for g in gold:
        v, h = article_vector(g, P.get(g["article_id"]))
        vecs.append(v)
        heads.append(h)
        k = (key or {}).get(g["article_id"], {})
        meta.append({"language": g.get("language"), "stratum": k.get("stratum"), "pool": k.get("pool")})
    V, H = np.stack(vecs), np.array(heads)
    out = {"n_gold": len(gold), "n_missing_predictions": sum(g["article_id"] not in P for g in gold),
           "n_predictions_not_in_gold": len(set(P) - {g["article_id"] for g in gold}),
           "overall": summarize(V, H, B, seed), "breakdowns": {}}
    for dim in ("stratum", "language", "pool"):
        vals = defaultdict(list)
        for i, m in enumerate(meta):
            vals[m[dim]].append(i)
        if dim != "language" and key is None:
            out["breakdowns"][dim] = "unavailable: pass --key (private key file) to enable"
            continue
        out["breakdowns"][dim] = {str(v): summarize(V[ix], H[ix], B, seed) for v, ix in sorted(
            vals.items(), key=lambda kv: str(kv[0]))}
    return out


def format_summary(rep: dict) -> str:
    def line(name: str, d: dict) -> str:
        f = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
        return (f"{name}: P={f(d['precision'])} R={f(d['recall'])} F1={f(d['f1'])} "
                f"(tp={d['tp']:,} fp={d['fp']:,} fn={d['fn']:,})")
    o = rep["overall"]
    h, c = o["headline_accident_disaster_crime"], o["extension_crop_report_SEPARATE"]
    ci = o.get("bootstrap_ci95", {})
    lines = [f"gold articles, {rep['n_gold']:,} (headline subset {o['n_headline_articles']:,}, "
             f"crop_report-only excluded {o['n_excluded_crop_report_only']:,}); "
             f"missing predictions, {rep['n_missing_predictions']:,}",
             line("HEADLINE event detection", h["event_detection"]),
             *[line(f"HEADLINE type {t}", d) for t, d in h["event_type_per_label"].items()],
             line("HEADLINE type micro", h["event_type_micro"]),
             f"HEADLINE type macro-F1: {h['event_type_macro_f1']}",
             line("HEADLINE evidence exact", h["evidence_exact"]),
             line("HEADLINE evidence overlap", h["evidence_overlap"]),
             f"HEADLINE location acc: {h['location_accuracy']}",
             f"HEADLINE counts: {h['count_exact_match']}",
             line("EXTENSION crop_report detection (separate)", c["detection"]),
             f"bootstrap 95% CI: {ci}"]
    return "\n".join(lines)


def run(gold_path: str, pred_path: str, key_path: str | None, B: int, seed: int) -> dict[str, Any]:
    import json
    key = json.load(open(key_path, encoding="utf-8"))["articles"] if key_path else None
    return evaluate(read_records(gold_path), read_records(pred_path), key, B, seed)
