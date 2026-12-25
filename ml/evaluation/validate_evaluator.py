"""Validate the end-to-end evaluator against HUMAN judgments (reviewer CSV(s) + private key).

No judgments => ``status: AWAITING_HUMAN_VALIDATION``. This module never invents judgments.

Judgment codes (column ``judgment`` of the review file; full names accepted, case-insensitive):
    CSM  correct semantic match            -> human_match = 1
    IM   incorrect match (values differ)   -> human_match = 0
    AI   ambiguous / insufficient info     -> excluded from match metrics
    IRL  incorrect reference label         -> human_match = 0 (and counts towards silver-reference error)
    IMP  incorrect model prediction        -> human_match = 0 (and counts towards model error)
    IEA  incorrect event alignment         -> human_match = 0 (event items)
For UNPAIRED items (prediction without reference or reference without prediction) only IRL / IMP / AI are meaningful:
    missing_reference (prediction, no reference): IRL = prediction is right, silver label missing/wrong; IMP = prediction unsupported
    missing_prediction (reference, no prediction): IRL = reference unsupported by article; IMP = reference right, model missed it

Estimates: unweighted AND Horvitz-Thompson weighted (w = 1 / inclusion_prob from the key); percentile bootstrap CIs
resampling cases within strata. With two reviewers, agreement (raw, Cohen kappa, Krippendorff nominal alpha) is computed
BEFORE adjudication; evaluator metrics use the adjudicated file when given (HUMAN_VALIDATED), else a single reviewer
(SINGLE_REVIEWER_PROVISIONAL) or are withheld (PENDING_ADJUDICATION).

    python -m ml.evaluation.validate_evaluator --key KEY.csv --reviewer-a A.csv [--reviewer-b B.csv] \
        [--adjudicated ADJ.csv] --out 11_EVALUATOR_VALIDATION_RESULTS.json [--label REAL] [--bootstrap 1000] [--seed 13]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CODES = {"CSM", "IM", "AI", "IRL", "IMP", "IEA"}
SYN = {"correct semantic match": "CSM", "correct_semantic_match": "CSM", "match": "CSM",
       "incorrect match": "IM", "incorrect_match": "IM", "no_match": "IM",
       "ambiguous": "AI", "insufficient": "AI", "ambiguous_or_insufficient": "AI", "ambiguous / insufficient information": "AI",
       "incorrect reference label": "IRL", "incorrect_reference_label": "IRL",
       "incorrect model prediction": "IMP", "incorrect_model_prediction": "IMP",
       "incorrect event alignment": "IEA", "incorrect_event_alignment": "IEA"}
COMMAND = ("python -m ml.evaluation.validate_evaluator --key <PRIVATE>/review_key.csv --reviewer-a <reviewer_A.csv> "
           "--reviewer-b <reviewer_B.csv> --adjudicated <adjudicated.csv> "
           "--out research_reports/preprint_v0.3/11_EVALUATOR_VALIDATION_RESULTS.json --bootstrap 1000 --seed 13")
ACCEPT = ("accept_strict", "accept_relaxed", "aligned")


def norm_code(x: str | None) -> str | None:
    t = (x or "").strip()
    if not t:
        return None
    u = t.upper()
    if u in CODES:
        return u
    return SYN.get(t.lower())


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_key(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    rows = json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else read_csv(p)
    return {r["case_id"]: r for r in rows}


def load_judgments(path: str | Path, col: str = "judgment") -> dict[str, str]:
    out = {}
    for r in read_csv(path):
        c = norm_code(r.get(col) or r.get("final_judgment"))
        if c:
            out[r["case_id"]] = c
    return out


# ---- statistics ----------------------------------------------------------------------------------------------- #

def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(a: list, b: list) -> float:
    """Two coders, no missing, nominal data."""
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    o = {(c, k): 0.0 for c in cats for k in cats}
    for x, y in zip(a, b):
        o[(x, y)] += 1
        o[(y, x)] += 1
    nc = {c: sum(o[(c, k)] for k in cats) for c in cats}
    tot = sum(nc.values())
    do = sum(o[(c, k)] for c in cats for k in cats if c != k) / tot
    de = sum(nc[c] * nc[k] for c in cats for k in cats if c != k) / (tot * (tot - 1)) if tot > 1 else float("nan")
    return float("nan") if not de or math.isnan(de) else 1 - do / de


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def bin_metrics(e: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """e = evaluator accepts, y = human says match; w = weights (1 => unweighted)."""
    tp = float(np.sum(w * (e & y))); fp = float(np.sum(w * (e & ~y)))
    fn = float(np.sum(w * (~e & y))); tn = float(np.sum(w * (~e & ~y)))
    n = tp + fp + fn + tn

    def r(a, b):
        return a / b if b > 0 else float("nan")
    p, rc = r(tp, tp + fp), r(tp, tp + fn)
    po = r(tp + tn, n)
    pe = r((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n) if n else float("nan")
    return {"acceptance_precision": p, "acceptance_recall": rc,
            "acceptance_f1": (2 * p * rc / (p + rc)) if (p + rc) and not math.isnan(p + rc) else float("nan"),
            "false_acceptance_rate": r(fp, fp + tn), "false_rejection_rate": r(fn, fn + tp),
            "agreement": po, "cohen_kappa": float("nan") if (pe == 1 or math.isnan(pe)) else (po - pe) / (1 - pe),
            "weighted_tp": tp, "weighted_fp": fp, "weighted_fn": fn, "weighted_tn": tn}


def _boot(strata: np.ndarray, fn, B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    labs = sorted(set(strata.tolist()))
    idx = {s: np.where(strata == s)[0] for s in labs}
    draws: dict[str, list] = defaultdict(list)
    for _ in range(B):
        sel = np.concatenate([rng.choice(idx[s], size=len(idx[s]), replace=True) for s in labs])
        for k, v in fn(sel).items():
            draws[k].append(v)
    out = {}
    for k, v in draws.items():
        a = np.array(v, float)
        a = a[~np.isnan(a)]
        out[k] = [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if len(a) >= max(10, B * 0.5) else [None, None]
    return out


def evaluate_matcher(items: list[dict], judg: dict[str, str], decision_key: str, B: int, seed: int) -> dict:
    """items: key rows for PAIRED/EVENT items; decision_key: 'evaluator_decision_P3' or 'v2_decision'."""
    rows = []
    for it in items:
        c = judg.get(it["case_id"])
        if c is None or c == "AI":
            continue
        d = it.get(decision_key, "")
        if d == "":
            continue
        e = d in ACCEPT or d == "accept"
        pi = float(it["inclusion_prob"]) if it.get("inclusion_prob") not in ("", None) else 1.0
        rows.append((e, c == "CSM", 1.0 / pi if pi > 0 else 1.0, it["stratum"], it))
    if not rows:
        return {"n_judged": 0}
    e = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); w = np.array([r[2] for r in rows]); st = np.array([r[3] for r in rows])
    unw = bin_metrics(e, y, np.ones(len(rows)))
    wt = bin_metrics(e, y, w)
    ci_u = _boot(st, lambda s: bin_metrics(e[s], y[s], np.ones(len(s))), B, seed) if B else {}
    ci_w = _boot(st, lambda s: bin_metrics(e[s], y[s], w[s]), B, seed) if B else {}
    res = {"n_judged": len(rows), "n_excluded_ambiguous": sum(1 for it in items if judg.get(it["case_id"]) == "AI"),
           "unweighted": unw, "unweighted_ci95": ci_u, "ht_weighted": wt, "ht_weighted_ci95": ci_w,
           "note": "HT-weighted estimates describe the sampled ITEM POPULATION (strata disjoint, sizes in the key); unweighted ones describe only the sample."}
    by = defaultdict(list)
    for (ev, yv, wv, s, it) in rows:
        d = it.get(decision_key, "")
        grp = (it.get("rule_id") or "accept_relaxed") if d == "accept_relaxed" else ("strict" if d in ("accept_strict", "accept") else
              ("aligned" if d == "aligned" else "reject:" + s.split(":")[0]))
        by[grp].append((ev, yv, wv))
    res["by_rule_category"] = {}
    for g, v in sorted(by.items()):
        n = len(v)
        agree = sum(1 for ev, yv, _ in v if ev == yv)
        lo, hi = wilson(agree, n)
        sw = sum(x[2] for x in v)
        res["by_rule_category"][g] = {"n": n, "agreement_with_human": agree / n, "agreement_wilson95": [lo, hi],
                                      "ht_weighted_agreement": sum(x[2] for x in v if x[0] == x[1]) / sw if sw else None,
                                      "human_match_rate": sum(1 for x in v if x[1]) / n}
    return res


def reference_quality(items: list[dict], judg: dict[str, str]) -> dict:
    """Silver-reference vs model correctness among judged items (separate from matcher correctness)."""
    out: dict = {}
    for scope, sel in (("all_items", items), ("paired_items", [i for i in items if i["item_type"] == "paired"]),
                       ("unpaired_items", [i for i in items if i["item_type"] == "unpaired"])):
        c = Counter(judg[i["case_id"]] for i in sel if i["case_id"] in judg)
        n = sum(c.values())
        out[scope] = {"n_judged": n, "counts": dict(c),
                      "share_incorrect_reference_label": c["IRL"] / n if n else None,
                      "share_incorrect_model_prediction": c["IMP"] / n if n else None,
                      "share_ambiguous": c["AI"] / n if n else None}
    by = defaultdict(Counter)
    for i in items:
        if i["case_id"] in judg:
            by[i["stratum"]][judg[i["case_id"]]] += 1
    out["by_stratum"] = {k: dict(v) for k, v in sorted(by.items())}
    return out


def agreement(a: dict[str, str], b: dict[str, str], B: int, seed: int) -> dict:
    ids = sorted(set(a) & set(b))
    x, y = [a[i] for i in ids], [b[i] for i in ids]
    xb = [("CSM" if v == "CSM" else ("AI" if v == "AI" else "NOT")) for v in x]
    yb = [("CSM" if v == "CSM" else ("AI" if v == "AI" else "NOT")) for v in y]
    out = {"n_both_judged": len(ids), "raw_agreement_6class": sum(p == q for p, q in zip(x, y)) / len(ids) if ids else None,
           "cohen_kappa_6class": cohen_kappa(x, y), "krippendorff_alpha_nominal_6class": krippendorff_alpha_nominal(x, y) if ids else None,
           "cohen_kappa_match_vs_not_vs_ambiguous": cohen_kappa(xb, yb)}
    if ids and B:
        rng = np.random.default_rng(seed)
        ks = []
        for _ in range(B):
            s = rng.integers(0, len(ids), len(ids))
            ks.append(cohen_kappa([x[i] for i in s], [y[i] for i in s]))
        ks = np.array(ks, float)
        ks = ks[~np.isnan(ks)]
        out["cohen_kappa_6class_ci95"] = [float(np.quantile(ks, .025)), float(np.quantile(ks, .975))] if len(ks) else [None, None]
    conf = Counter(zip(x, y))
    out["disagreements"] = {f"{p}->{q}": v for (p, q), v in sorted(conf.items()) if p != q}
    return out


def run(key_path, reviewer_a, reviewer_b, adjudicated, label, B, seed) -> dict:
    res = {"label": label, "command_to_run_later": COMMAND, "bootstrap": B, "seed": seed}
    paths = [p for p in (reviewer_a, reviewer_b, adjudicated) if p]
    if not key_path or not Path(key_path).exists() or not any(Path(p).exists() and load_judgments(p) for p in paths):
        res.update({"status": "AWAITING_HUMAN_VALIDATION",
                    "reason": "no non-empty reviewer judgment file was supplied; NO judgments have been generated by any model or script",
                    "metrics": None})
        return res
    key = load_key(key_path)
    ja = load_judgments(reviewer_a) if reviewer_a and Path(reviewer_a).exists() else {}
    jb = load_judgments(reviewer_b) if reviewer_b and Path(reviewer_b).exists() else {}
    jadj = load_judgments(adjudicated) if adjudicated and Path(adjudicated).exists() else {}
    items = [v for v in key.values()]
    res["n_key_cases"] = len(items)
    if ja and jb:
        res["inter_annotator_agreement_before_adjudication"] = agreement(ja, jb, B, seed)
    if jadj:
        final, status = jadj, "HUMAN_VALIDATED" if (ja and jb) else "ADJUDICATED_WITHOUT_TWO_INDEPENDENT_REVIEWERS"
    elif ja and jb:
        final, status = {}, "PENDING_ADJUDICATION"
    else:
        final, status = (ja or jb), "SINGLE_REVIEWER_PROVISIONAL"
    res["status"] = status
    if not final:
        res["metrics"] = None
        res["reason"] = "two reviewers present but no adjudicated file: matcher metrics withheld; run adjudication of disagreements first"
        return res
    paired = [i for i in items if i["item_type"] in ("paired", "event")]
    res["matcher_P3_corrected"] = evaluate_matcher(paired, final, "evaluator_decision_P3", B, seed)
    if any(i.get("v2_decision") for i in paired):
        res["matcher_e2e_v2_relaxed"] = evaluate_matcher([i for i in paired if i["item_type"] == "paired"], final, "v2_decision", B, seed)
    res["reference_vs_model_error"] = reference_quality(items, final)
    res["judged_cases"] = len(final)
    return res


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(o) or math.isinf(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key")
    ap.add_argument("--reviewer-a")
    ap.add_argument("--reviewer-b")
    ap.add_argument("--adjudicated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="REAL")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    res = run(a.key, a.reviewer_a, a.reviewer_b, a.adjudicated, a.label, a.bootstrap, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_clean(res), indent=2), encoding="utf-8")
    print(res["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
