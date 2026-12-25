"""Duplicate / near-duplicate grouping primitives for the v3 leakage-controlled splits.

Everything here is deterministic, dependency-light (numpy only) and text-free in its
outputs: functions return integer group labels, never text.

Normalisation
    ``normalize_text`` is imported from :mod:`ml.evaluation.audit_leakage` (NFKC, casefold,
    drop ZWJ/ZWNJ, punctuation -> space, collapse whitespace; the Bengali block U+0980-09FF is
    preserved) so that the audit and the splitter agree on what "the same text" means.

Near-duplicates
    Word k-shingles (default k=5 for articles/sentences, k=3 for NER token sequences), exact
    Jaccard >= ``threshold`` (default 0.8), candidate generation with a rarest-first prefix
    filter (same algorithm as ``audit_leakage.find_near_duplicates`` but all-pairs and
    union-find based).  Blocks larger than ``max_block`` are skipped and *counted* in the
    returned stats (``blocks_skipped`` > 0 means grouping may be incomplete).

Groups
    ``group_texts`` -> exact-normalised-text groups, merged with near-duplicate pairs and any
    caller supplied extra link keys (article id suffix, incident cluster, ...) by union-find.
    Group labels are renumbered 0..G-1 in order of first row occurrence (stable).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from ml.evaluation.audit_leakage import jaccard, normalize_text, shingles

__all__ = ["partition_group_counts", "UnionFind", "GroupResult", "near_duplicate_pairs", "group_texts", "relabel",
           "link_rows_by_key", "normalize_text", "shingles", "jaccard"]


class UnionFind:
    """Array-backed union-find with path halving; ``find`` is iterative."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def labels(self) -> list[int]:
        return [self.find(i) for i in range(len(self.parent))]


def relabel(roots: Sequence[int]) -> np.ndarray:
    """Renumber arbitrary root ids to 0..G-1 by order of first occurrence (stable)."""
    mapping: dict[int, int] = {}
    out = np.empty(len(roots), dtype=np.int64)
    for i, r in enumerate(roots):
        out[i] = mapping.setdefault(r, len(mapping))
    return out


def near_duplicate_pairs(sets: Sequence[frozenset], threshold: float = 0.8, max_block: int = 2000,
                         uf: UnionFind | None = None):
    """All pairs with exact Jaccard >= threshold (prefix-filter candidates).

    If ``uf`` is given, qualifying pairs are united into it and pairs already in the same
    component are not re-verified (large speed-up on duplicate-heavy corpora).
    Returns ``(pairs, stats)``; ``pairs`` is a list of ``(i, j, jaccard)`` (only verified
    pairs that were not skipped through ``uf``).
    """
    n = len(sets)
    df: Counter = Counter()
    for s in sets:
        df.update(s)
    postings: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        if not s:
            continue
        ordered = sorted(s, key=lambda h: (df[h], h))
        plen = len(ordered) - math.ceil(threshold * len(ordered)) + 1
        for h in ordered[:max(plen, 1)]:
            postings[h].append(i)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int, float]] = []
    skipped = verified = 0
    for h in sorted(postings):                       # sorted: deterministic iteration order
        members = postings[h]
        m = len(members)
        if m < 2:
            continue
        if m > max_block:
            skipped += 1
            continue
        for a in range(m):
            i = members[a]
            la = len(sets[i])
            for b in range(a + 1, m):
                j = members[b]
                key = (i, j) if i < j else (j, i)
                if key in seen:
                    continue
                seen.add(key)
                lb = len(sets[j])
                if min(la, lb) < threshold * max(la, lb):
                    continue
                if uf is not None and uf.find(i) == uf.find(j):
                    continue
                verified += 1
                jac = jaccard(sets[i], sets[j])
                if jac >= threshold:
                    pairs.append((key[0], key[1], round(jac, 4)))
                    if uf is not None:
                        uf.union(i, j)
    return pairs, {"docs": n, "blocks": len(postings), "blocks_skipped": skipped,
                   "pairs_verified": verified}


class GroupResult:
    """Row -> group labels plus diagnostics (no text)."""

    def __init__(self, group_of: np.ndarray, stats: dict):
        self.group_of = group_of
        self.stats = stats

    @property
    def n_groups(self) -> int:
        return int(self.group_of.max()) + 1 if len(self.group_of) else 0


def link_rows_by_key(uf: UnionFind, keys: Iterable) -> int:
    """Union rows (== uf element ids) that share the same non-None key. Returns #unions."""
    first: dict = {}
    n = 0
    for i, k in enumerate(keys):
        if k is None:
            continue
        if k in first:
            n += uf.union(first[k], i)
        else:
            first[k] = i
    return n


def group_texts(texts: Sequence[str], *, shingle_k: int = 5, threshold: float = 0.8,
                max_block: int = 2000, normalizer: Callable[[str], str] = normalize_text,
                extra_link_keys: Sequence[Sequence] | None = None,
                extra_link_multi: Sequence[Sequence[Sequence]] | None = None,
                near_duplicates: bool = True) -> GroupResult:
    """Group rows by exact normalised text, then merge near-duplicates and extra keys.

    ``extra_link_multi``: list of link spaces; each is a per-row list of keys (a row may carry several
    keys, e.g. several incident ids) and rows sharing ANY key of the same space are unified.
    ``extra_link_keys``: list of per-row key sequences (e.g. id suffix, incident id); rows with the
    same non-None key in any one sequence end up in the same group.
    Empty normalised text (e.g. punctuation only) is keyed by the raw string so unrelated
    punctuation-only rows are not merged.
    """
    n = len(texts)
    norms = [normalizer(t) for t in texts]
    uniq: dict[str, int] = {}
    row_u = np.empty(n, dtype=np.int64)
    for i, (t, nt) in enumerate(zip(texts, norms)):
        key = nt if nt else "\x00raw:" + str(t)
        row_u[i] = uniq.setdefault(key, len(uniq))
    keys = list(uniq)
    uf_u = UnionFind(len(keys))
    stats = {"rows": n, "unique_normalized": len(keys), "shingle_k": shingle_k,
             "threshold": threshold, "max_block": max_block}
    if near_duplicates:
        sets = [shingles(k, shingle_k) if not k.startswith("\x00raw:") else frozenset() for k in keys]
        pairs, st = near_duplicate_pairs(sets, threshold, max_block, uf=uf_u)
        stats.update({"near_pairs_merged": len(pairs), **{f"nd_{k}": v for k, v in st.items()}})
    root_u = uf_u.labels()
    uf = UnionFind(n)
    first_of_root: dict[int, int] = {}
    for i in range(n):
        r = root_u[row_u[i]]
        if r in first_of_root:
            uf.union(first_of_root[r], i)
        else:
            first_of_root[r] = i
    stats["groups_text_only"] = len(set(uf.labels()))
    for ki, keyseq in enumerate(extra_link_keys or []):
        stats[f"extra_link_{ki}_unions"] = link_rows_by_key(uf, keyseq)
    for ki, space in enumerate(extra_link_multi or []):
        first: dict = {}
        n_u = 0
        for i, keys_i in enumerate(space):
            for k in keys_i or ():
                if k in first:
                    n_u += uf.union(first[k], i)
                else:
                    first[k] = i
        stats[f"extra_multi_{ki}_unions"] = n_u
    group_of = relabel(uf.labels())
    stats["groups"] = int(group_of.max()) + 1 if n else 0
    sizes = np.bincount(group_of) if n else np.array([], dtype=int)
    stats["groups_size_gt1"] = int((sizes > 1).sum())
    stats["largest_group_rows"] = int(sizes.max()) if n else 0
    stats["rows_in_groups_size_gt1"] = int(sizes[sizes > 1].sum())
    return GroupResult(group_of, stats)


def partition_group_counts(group_of: Sequence[int], part: Sequence[int], names=("train", "valid", "test")) -> dict:
    """#distinct groups per partition (part < 0 = dropped/ignored) and #groups present in >1 partition."""
    seen: dict[int, set] = defaultdict(set)
    for g, p in zip(group_of, part):
        if p >= 0:
            seen[int(g)].add(int(p))
    out = {n: sum(1 for v in seen.values() if i in v) for i, n in enumerate(names)}
    out["groups_in_more_than_one_partition"] = sum(1 for v in seen.values() if len(v) > 1)
    return out
