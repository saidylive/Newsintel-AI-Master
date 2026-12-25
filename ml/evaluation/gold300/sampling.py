"""Reproducible, group-aware stratified sampling for Gold-300.

Pipeline: load pools -> per-cell cap -> exact dedup -> near-dup removal ->
incident grouping -> disjoint pilot/test selection -> manifest.

Stratum = the candidate label used ONLY to stratify (rule/silver derived; it is
never gold and never reaches annotators). Cell = (stratum, pool).

Incident groups: union of (a) equal ``incident_id``/``cluster_id`` values when the
input carries them and (b) word-3-shingle Jaccard >= ``group_threshold``
(default 0.4, a PROPOSED same-incident proxy). Near-duplicates (Jaccard >=
``near_dup_threshold``, default 0.8) are dropped, keeping the first by
(pool order, article_id). Selection takes at most one article per group and a
group is owned by one split, so pilot/test never share an incident.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ml.evaluation.gold300.common import (
    POOLS, SCHEMA_VERSION, STRATA, detect_language, jaccard, lib_versions,
    read_records, sha256_file, sha256_text, shingles, text_key,
)

GROUP_COLS = ("incident_id", "cluster_id")
DEFAULT_SILVER_COLS = (
    "silver_label", "silver_event_types", "pass1_event_type", "event_type", "confidence",
    "prefilter_signals", "prefilter_keep", "cosine", "label",
)
DEFAULT_PER_CELL = {"pilot": 5, "test": 25}  # 5 strata x 2 pools x (5|25) = 50|250
DEFAULT_PILOT, DEFAULT_TEST = 50, 250


@dataclass(slots=True, frozen=True)
class SampleParams:
    seed: int = 0
    stratum_col: str = "candidate_stratum"
    near_dup_threshold: float = 0.8
    group_threshold: float = 0.4
    shingle_k: int = 3
    max_df: int = 50          # shingles in more articles than this are not indexed
    cap_multiplier: int = 20  # per-cell pre-subsample = cap_multiplier * (pilot+test quota)
    silver_cols: tuple[str, ...] = DEFAULT_SILVER_COLS


def default_quotas() -> dict[str, dict[str, dict[str, int]]]:
    return {s: {st: {p: DEFAULT_PER_CELL[s] for p in POOLS} for st in STRATA}
            for s in ("pilot", "test")}


def load_quotas(spec: dict | None) -> dict[str, dict[str, dict[str, int]]]:
    """``spec`` = {"pilot": {stratum: {pool: n}}, "test": ...}; missing cells -> 0."""
    if spec is None:
        return default_quotas()
    out: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("pilot", "test"):
        out[split] = {}
        for st in STRATA:
            cell = (spec.get(split) or {}).get(st) or {}
            bad = set(cell) - set(POOLS)
            if bad:
                raise ValueError(f"unknown pool(s) {bad} in quotas")
            out[split][st] = {p: int(cell.get(p, 0)) for p in POOLS}
    return out


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)  # smallest id is the root -> stable


def _load_pool(paths: list[str], pool: str, params: SampleParams,
               report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        for r in read_records(path):
            for need in ("article_id", "body", params.stratum_col):
                if r.get(need) in (None, ""):
                    report["rows_missing_required"] += 1
                    break
            else:
                r = dict(r)
                r["_pool"] = pool
                r["article_id"] = str(r["article_id"])
                rows.append(r)
    return rows


def sample(accepted: list[str], rejected: list[str], params: SampleParams,
           quotas: dict | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    quotas = load_quotas(quotas)
    rep: dict[str, Any] = {"rows_missing_required": 0, "duplicate_article_id": 0,
                           "in_both_pools": 0, "unknown_stratum": Counter(),
                           "exact_dup_dropped": 0, "near_dup_dropped": 0}
    pools = {"rule_accepted": _load_pool(accepted, "rule_accepted", params, rep),
             "rule_rejected": _load_pool(rejected, "rule_rejected", params, rep)}
    rep["rows_loaded"] = {p: len(v) for p, v in pools.items()}

    # id-level dedup; article present in both pools stays in rule_accepted
    seen: dict[str, dict] = {}
    for pool in POOLS:
        for r in sorted(pools[pool], key=lambda x: x["article_id"]):
            if r["article_id"] in seen:
                rep["in_both_pools" if seen[r["article_id"]]["_pool"] != pool
                    else "duplicate_article_id"] += 1
                continue
            if r[params.stratum_col] not in STRATA:
                rep["unknown_stratum"][str(r[params.stratum_col])] += 1
                continue
            seen[r["article_id"]] = r

    # per-cell deterministic cap
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in seen.values():
        cells[(r[params.stratum_col], r["_pool"])].append(r)
    cands: list[dict] = []
    rep["cell_pool_size"], rep["cell_after_cap"] = {}, {}
    for (st, pool) in sorted(cells):
        rows = sorted(cells[(st, pool)], key=lambda x: x["article_id"])
        rep["cell_pool_size"][f"{st}|{pool}"] = len(rows)
        need = quotas["pilot"][st][pool] + quotas["test"][st][pool]
        cap = max(need, 1) * params.cap_multiplier
        if len(rows) > cap:
            rows = random.Random(f"{params.seed}:cap:{st}:{pool}").sample(rows, cap)
        rep["cell_after_cap"][f"{st}|{pool}"] = len(rows)
        cands.extend(rows)
    cands.sort(key=lambda x: (POOLS.index(x["_pool"]), x["article_id"]))

    # exact dedup
    kept, keys = [], {}
    for r in cands:
        k = sha256_text(text_key(r.get("title"), r["body"]))
        if k in keys:
            rep["exact_dup_dropped"] += 1
            continue
        keys[k] = r["article_id"]
        kept.append(r)

    # near-dup removal + group edges via inverted index (exact Jaccard on candidates)
    sh = {r["article_id"]: shingles(f"{r.get('title') or ''} {r['body']}", params.shingle_k)
          for r in kept}
    index: dict[int, list[str]] = defaultdict(list)
    uf = _UF()
    final: list[dict] = []
    for r in kept:
        aid = r["article_id"]
        uf.find(aid)
        s = sh[aid]
        hits = Counter()
        for g in s:
            lst = index.get(g)
            if lst and len(lst) <= params.max_df:
                hits.update(lst)
        dup = False
        sims = []
        for other, _ in hits.items():
            j = jaccard(s, sh[other])
            if j >= params.near_dup_threshold:
                dup = True
                break
            if j >= params.group_threshold:
                sims.append(other)
        if dup:
            rep["near_dup_dropped"] += 1
            continue
        for o in sims:
            uf.union(aid, o)
        for g in s:
            index[g].append(aid)
        final.append(r)
    by_gid: dict[str, list[str]] = defaultdict(list)
    for col in GROUP_COLS:  # reuse upstream cluster ids when present
        for r in final:
            v = r.get(col)
            if v not in (None, ""):
                by_gid[f"{col}:{v}"].append(r["article_id"])
    for ids in by_gid.values():
        for other in ids[1:]:
            uf.union(ids[0], other)
    group_of = {r["article_id"]: "grp-" + uf.find(r["article_id"]) for r in final}
    rep["n_after_dedup"] = len(final)
    rep["n_groups"] = len(set(group_of.values()))

    # selection: pilot first, then test; group owned by one split, one article per group
    owner: dict[str, str] = {}
    chosen: list[dict[str, Any]] = []
    shortfalls: list[dict[str, Any]] = []
    for split in ("pilot", "test"):
        for st in STRATA:
            for pool in POOLS:
                q = quotas[split][st][pool]
                if q == 0:
                    continue
                elig = [r for r in final if r[params.stratum_col] == st and r["_pool"] == pool
                        and group_of[r["article_id"]] not in owner]
                elig.sort(key=lambda x: x["article_id"])
                random.Random(f"{params.seed}:{split}:{st}:{pool}").shuffle(elig)
                got = 0
                for r in elig:
                    g = group_of[r["article_id"]]
                    if g in owner:
                        continue
                    owner[g] = split
                    chosen.append(_selection_row(r, split, st, group_of[r["article_id"]], params))
                    got += 1
                    if got == q:
                        break
                if got < q:
                    shortfalls.append({"split": split, "stratum": st, "pool": pool,
                                       "requested": q, "selected": got, "shortfall": q - got,
                                       "eligible_before_selection": len(elig)})
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "inputs": [{"path": str(p), "pool": pool, "sha256": sha256_file(p)}
                   for pool, ps in (("rule_accepted", accepted), ("rule_rejected", rejected))
                   for p in ps],
        "params": asdict(params),
        "quotas": quotas,
        "versions": lib_versions(),
        "report": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in rep.items()},
        "selected": dict(Counter(f"{c['split']}|{c['stratum']}|{c['pool']}" for c in chosen)),
        "n_selected": {s: sum(1 for c in chosen if c["split"] == s) for s in ("pilot", "test")},
        "shortfalls": shortfalls,
        "selection_id_sha256": sha256_text("\n".join(sorted(f"{c['split']}:{c['article_id']}"
                                                            for c in chosen))),
        "notes": "Strata/pools/silver columns are PRIVATE; none are gold labels.",
    }
    return chosen, manifest


def _selection_row(r: dict, split: str, stratum: str, group: str, p: SampleParams) -> dict:
    return {
        "article_id": r["article_id"], "title": r.get("title") or "", "body": r["body"],
        "language": r.get("language") or detect_language(r["body"]),
        "split": split, "stratum": stratum, "pool": r["_pool"], "group_id": group,
        "silver": {c: r[c] for c in p.silver_cols if c in r and c != p.stratum_col},
        "stratum_source_col": p.stratum_col,
        "label_provenance": "silver_or_rule_stratum_not_gold",
    }


def summarize(manifest: dict) -> str:
    n = manifest["n_selected"]
    lines = [f"selected, pilot={n['pilot']:,} test={n['test']:,}",
             f"after dedup, {manifest['report']['n_after_dedup']:,} articles in "
             f"{manifest['report']['n_groups']:,} groups"]
    for s in manifest["shortfalls"]:
        lines.append(f"SHORTFALL {s['split']}/{s['stratum']}/{s['pool']}: "
                     f"{s['selected']}/{s['requested']}")
    return "\n".join(lines)
