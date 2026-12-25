"""Inter-annotator agreement (two annotators), implemented from scratch.

Cohen's kappa (binary/nominal), Krippendorff's alpha (nominal, missing allowed),
span F1 (exact + overlap), count exact agreement, seeded bootstrap CIs over articles.
crop_report is reported under its own key, outside the headline block.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, Callable, Sequence

from ml.evaluation.gold300.common import (
    COUNT_FIELDS, EXTENSION_TYPES, SUPPORTED_TYPES, read_records,
)


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """kappa = (po-pe)/(1-pe). None when undefined (empty input or pe == 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe == 1.0:
        return None
    return (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(units: Sequence[Sequence[Any]]) -> float | None:
    """units[u] = values from the coders for unit u (None = missing).
    alpha = 1 - (n-1) * sum_{c!=k} o_ck / sum_{c!=k} n_c n_k  (coincidence matrix)."""
    o: Counter = Counter()
    for vals in units:
        v = [x for x in vals if x is not None]
        m = len(v)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[(v[i], v[j])] += 1.0 / (m - 1)
    nc: Counter = Counter()
    for (c, _k), w in o.items():
        nc[c] += w
    n = sum(nc.values())
    if n <= 1:
        return None
    d_obs = sum(w for (c, k), w in o.items() if c != k)
    d_exp = sum(nc[c] * nc[k] for c in nc for k in nc if c != k)
    if d_exp == 0:
        return None  # a single category: alpha undefined
    return 1.0 - (n - 1) * d_obs / d_exp


def _spans(ann: dict, key: str = "evidence_spans", types: tuple[str, ...] | None = None):
    return [(s["start"], s["end"]) for s in ann.get(key) or []
            if types is None or s.get("event_type", s.get("type")) in types]


def span_counts(a: list[tuple[int, int]], b: list[tuple[int, int]], mode: str) -> tuple[int, int, int]:
    """(tp, fp, fn) treating `a` as reference. Greedy one-to-one matching.
    exact: identical offsets; overlap: >= 1 shared character."""
    used: set[int] = set()
    tp = 0
    for s in sorted(a):
        for j, t in enumerate(sorted(b)):
            if j in used:
                continue
            hit = s == t if mode == "exact" else (s[0] < t[1] and t[0] < s[1])
            if hit:
                used.add(j)
                tp += 1
                break
    return tp, len(b) - tp, len(a) - tp


def f1_from(tp: int, fp: int, fn: int) -> float | None:
    if tp + fp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def _boot(stat: Callable[[list[int]], float | None], n: int, B: int, seed: int) -> list[float | None]:
    rng = random.Random(f"{seed}:boot")
    vals = []
    for _ in range(B):
        v = stat([rng.randrange(n) for _ in range(n)])
        if v is not None:
            vals.append(v)
    if len(vals) < max(10, B // 2):
        return [None, None]
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]]


def agreement(a_anns: list[dict], b_anns: list[dict], B: int = 1000, seed: int = 0) -> dict[str, Any]:
    A = {x["article_id"]: x for x in a_anns}
    Bm = {x["article_id"]: x for x in b_anns}
    ids = sorted(set(A) & set(Bm))
    n = len(ids)
    a = [A[i] for i in ids]
    b = [Bm[i] for i in ids]
    out: dict[str, Any] = {"n_articles_both": n, "n_only_a": len(set(A) - set(Bm)),
                           "n_only_b": len(set(Bm) - set(A)), "bootstrap_B": B, "seed": seed}
    if n == 0:
        return out

    def kappa_block(xa: list, xb: list) -> dict:
        k = cohen_kappa(xa, xb)
        ci = _boot(lambda idx: cohen_kappa([xa[i] for i in idx], [xb[i] for i in idx]), n, B, seed)
        al = krippendorff_alpha_nominal(list(zip(xa, xb)))
        return {"kappa": k, "kappa_ci95": ci, "alpha_nominal": al, "n": n,
                "percent_agreement": sum(p == q for p, q in zip(xa, xb)) / n}

    out["event_present"] = kappa_block([x.get("event_present") for x in a],
                                       [x.get("event_present") for x in b])
    out["event_type_headline"] = {t: kappa_block([t in (x.get("event_types") or []) for x in a],
                                                 [t in (x.get("event_types") or []) for x in b])
                                  for t in SUPPORTED_TYPES}
    out["event_type_extension_crop_report"] = {t: kappa_block(
        [t in (x.get("event_types") or []) for x in a], [t in (x.get("event_types") or []) for x in b])
        for t in EXTENSION_TYPES}

    def span_block(key: str, types: tuple[str, ...] | None) -> dict:
        res = {}
        for mode in ("exact", "overlap"):
            per = [span_counts(_spans(x, key, types), _spans(y, key, types), mode) for x, y in zip(a, b)]
            tot = [sum(p[i] for p in per) for i in range(3)]
            ci = _boot(lambda idx: f1_from(*[sum(per[i][j] for i in idx) for j in range(3)]), n, B, seed)
            res[mode] = {"f1": f1_from(*tot), "f1_ci95": ci, "tp": tot[0], "fp_b_extra": tot[1],
                         "fn_a_only": tot[2]}
        return res

    out["evidence_span_headline"] = span_block("evidence_spans", SUPPORTED_TYPES)
    out["evidence_span_extension_crop_report"] = span_block("evidence_spans", EXTENSION_TYPES)
    out["entity_span_all_types"] = span_block("entities", None)

    counts = {}
    for f in COUNT_FIELDS:
        va = [(x.get("counts") or {}).get(f) for x in a]
        vb = [(y.get("counts") or {}).get(f) for y in b]
        either = [i for i in range(n) if va[i] is not None or vb[i] is not None]
        agree = sum(va[i] == vb[i] for i in either)
        counts[f] = {"exact_agreement": agree / len(either) if either else None,
                     "denominator_either_reported": len(either),
                     "both_null": n - len(either),
                     "ci95": _boot(lambda idx, e=either, va=va, vb=vb:
                                   sum(va[e[i]] == vb[e[i]] for i in idx) / len(idx),
                                   len(either), B, seed) if either else [None, None]}
    out["counts"] = counts
    return out


def run(a_path: str, b_path: str, B: int, seed: int) -> dict[str, Any]:
    return agreement(read_records(a_path), read_records(b_path), B, seed)
