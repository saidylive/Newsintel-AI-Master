"""Group-aware stratified assignment of groups to train/valid/test.

Greedy iterative algorithm (as in StratifiedGroupKFold, generalised to weighted classes and
pre-fixed groups):

1. ``M`` is a (groups x classes) count matrix; column 0 is always the row count so the split
   sizes are controlled too.  ``T = M.sum(0)``; each split ``s`` has target ``f_s * T``.
2. Pre-fixed groups (``fixed[g] >= 0``) are added to their split first.
3. Remaining groups are processed in order of decreasing *largest relative class mass*
   (``max_c M[g,c]/T_c``, so groups holding rare classes and big groups go first; ties broken
   by a seeded permutation) and each is put in the split that minimises the increase of
   ``sum_c w_c * (assigned_sc - f_s T_c)^2 / (f_s T_c + 1)``; ties are broken by the seeded rng.

Deterministic for a given (M, targets, seed).  Different seeds permute tie-breaking and the
processing order of equal-mass groups, hence give different (but equally stratified) splits.
"""
from __future__ import annotations

import numpy as np

SPLITS = ("train", "valid", "test")


def assign_groups(M: np.ndarray, fractions=(0.8, 0.1, 0.1), *, seed: int = 13,
                  weights: np.ndarray | None = None, fixed: np.ndarray | None = None) -> np.ndarray:
    """Return an int array (len = #groups) with the split index 0/1/2 of every group."""
    M = np.asarray(M, dtype=float)
    G, C = M.shape
    f = np.asarray(fractions, dtype=float)
    f = f / f.sum()
    w = np.ones(C) if weights is None else np.asarray(weights, dtype=float)
    T = M.sum(0)
    tgt = np.outer(f, T)                       # (3, C)
    denom = tgt + 1.0
    cur = np.zeros((len(f), C))
    out = np.full(G, -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if fixed is not None:
        fixed = np.asarray(fixed)
        for g in np.nonzero(fixed >= 0)[0]:
            out[g] = fixed[g]
            cur[fixed[g]] += M[g]
    free = np.nonzero(out < 0)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(T > 0, M[free] / np.where(T > 0, T, 1), 0.0).max(axis=1) if len(free) else np.array([])
    perm = rng.permutation(len(free))
    order = free[perm][np.argsort(-rel[perm], kind="stable")]
    for g in order:
        new = cur + M[g]                                           # (3, C)
        delta = (w * ((new - tgt) ** 2 - (cur - tgt) ** 2) / denom).sum(axis=1)
        best = np.flatnonzero(delta <= delta.min() + 1e-12)
        s = int(best[0]) if len(best) == 1 else int(rng.choice(best))
        out[g] = s
        cur[s] += M[g]
    return out
