"""Gold-300 v0.3 wrapper sampler: language quota + inclusion probabilities + private export.

Reuses the existing building blocks (``common``: text_key/shingles/jaccard, ``sampling``: SampleParams,
quota loading, union-find grouping, group columns; ``export``: blinded export + key) and adds what the
v0.1 sampler cannot do:

* a per-(split, stratum, pool) cell **language quota**: at least ``ceil(min_en_share * quota)`` English
  articles where English candidates exist; if English is short the remaining slots are filled with the
  other language and the English shortfall is reported (never silent, never faked);
* cell/language **population sizes and approximate inclusion probabilities** in the manifest so that
  analyses can reweight (the manifest holds only salted id hashes, no text);
* self-check that no selected article is in the exclusion list.

With ``min_en_share=0`` and candidate pools smaller than the v0.1 cap, the selection is IDENTICAL to
``ml.evaluation.gold300.sampling.sample`` (same RNG streams; asserted in tests).

    python -m ml.evaluation.gold300.sampling_v03 --pools-dir <PRIVATE>/pools --private-out <PRIVATE> \
        --manifest-out research_reports/preprint_v0.3/manifests/gold300_selection_manifest.json \
        --exclusions research_reports/preprint_v0.3/manifests/gold300_exclusions.json --seed 20260101
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ml.evaluation.gold300 import export as export_mod
from ml.evaluation.gold300.common import (
    POOLS, SCHEMA_VERSION, STRATA, detect_language, jaccard, lib_versions, read_records,
    sha256_file, sha256_text, shingles, text_key, write_json, write_jsonl,
)
from ml.evaluation.gold300.sampling import GROUP_COLS, SampleParams, _UF, _load_pool, load_quotas

PRIVATE_META_COLS = ("stratum_rule", "keyword_hits_str", "embedding_hits_str", "embedding_top_type",
                     "embedding_top_score")
DEFAULT_MIN_EN_SHARE = 0.30  # PROPOSED


def _salted(salt: str, s: str, n: int = 16) -> str:
    return hashlib.sha256(f"{salt}:{s}".encode()).hexdigest()[:n]


def _year(r: dict) -> str:
    return str(r.get("published_at") or "")[:4] or "unknown"


def sample_v03(accepted: list[str], rejected: list[str], params: SampleParams,
               quotas: dict | None = None, min_en_share: float = DEFAULT_MIN_EN_SHARE,
               pool_manifest: dict | None = None, salt: str = "gold300-manifest",
               exclusion_hashes: set[str] | None = None) -> tuple[list[dict], dict]:
    quotas = load_quotas(quotas)
    rep: dict[str, Any] = {"rows_missing_required": 0, "duplicate_article_id": 0, "in_both_pools": 0,
                           "unknown_stratum": Counter(), "exact_dup_dropped": 0, "near_dup_dropped": 0}
    pools = {"rule_accepted": _load_pool(accepted, "rule_accepted", params, rep),
             "rule_rejected": _load_pool(rejected, "rule_rejected", params, rep)}
    rep["rows_loaded"] = {p: len(v) for p, v in pools.items()}

    seen: dict[str, dict] = {}
    for pool in POOLS:
        for r in sorted(pools[pool], key=lambda x: x["article_id"]):
            if r["article_id"] in seen:
                rep["in_both_pools" if seen[r["article_id"]]["_pool"] != pool else "duplicate_article_id"] += 1
                continue
            if r[params.stratum_col] not in STRATA:
                rep["unknown_stratum"][str(r[params.stratum_col])] += 1
                continue
            r["language"] = r.get("language") or detect_language(r["body"])
            seen[r["article_id"]] = r
    cands = sorted(seen.values(), key=lambda x: (POOLS.index(x["_pool"]), x["article_id"]))

    # exact dedup (same normalisation as v0.1)
    kept, keys = [], {}
    for r in cands:
        k = sha256_text(text_key(r.get("title"), r["body"]))
        if k in keys:
            rep["exact_dup_dropped"] += 1
            continue
        keys[k] = r["article_id"]
        kept.append(r)

    # near-dup removal + incident grouping (same thresholds / algorithm as v0.1)
    sh = {r["article_id"]: shingles(f"{r.get('title') or ''} {r['body']}", params.shingle_k) for r in kept}
    index: dict[int, list[str]] = defaultdict(list)
    uf = _UF()
    final: list[dict] = []
    for r in kept:
        aid = r["article_id"]
        uf.find(aid)
        s = sh[aid]
        hits: Counter = Counter()
        for g in s:
            lst = index.get(g)
            if lst and len(lst) <= params.max_df:
                hits.update(lst)
        dup, sims = False, []
        for other in hits:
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
    for col in GROUP_COLS:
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
    rep["candidates_after_dedup_by_cell_language"] = dict(sorted(Counter(
        f"{r['_pool']}|{r[params.stratum_col]}|{r['language']}" for r in final).items()))

    owner: dict[str, str] = {}
    chosen: list[dict] = []
    shortfalls: list[dict] = []
    lang_shortfalls: list[dict] = []
    for split in ("pilot", "test"):
        for st in STRATA:
            for pool in POOLS:
                q = quotas[split][st][pool]
                if q == 0:
                    continue
                elig = [r for r in final if r[params.stratum_col] == st and r["_pool"] == pool
                        and group_of[r["article_id"]] not in owner]
                elig.sort(key=lambda x: x["article_id"])
                random.Random(f"{params.seed}:{split}:{st}:{pool}").shuffle(elig)  # same stream as v0.1
                en_min = math.ceil(min_en_share * q - 1e-9) if min_en_share > 0 else 0
                picked: list[dict] = []
                for phase in ("en", "any"):
                    for r in elig:
                        if len(picked) >= q or (phase == "en" and sum(
                                1 for x in picked if x["language"] == "en") >= en_min):
                            break
                        g = group_of[r["article_id"]]
                        if g in owner or (phase == "en" and r["language"] != "en"):
                            continue
                        owner[g] = split
                        picked.append(r)
                n_en = sum(1 for x in picked if x["language"] == "en")
                for r in picked:
                    chosen.append(_row(r, split, st, group_of[r["article_id"]], params))
                if len(picked) < q:
                    shortfalls.append({"split": split, "stratum": st, "pool": pool, "requested": q,
                                       "selected": len(picked), "shortfall": q - len(picked),
                                       "eligible_before_selection": len(elig)})
                if min_en_share > 0 and n_en < en_min:
                    lang_shortfalls.append({
                        "split": split, "stratum": st, "pool": pool, "en_requested_min": en_min,
                        "en_selected": n_en, "en_shortfall": en_min - n_en,
                        "en_candidates_available": sum(1 for r in elig if r["language"] == "en"),
                        "filled_with_bn": sum(1 for x in picked if x["language"] != "en")})

    manifest = _manifest(chosen, accepted, rejected, params, quotas, rep, shortfalls, lang_shortfalls,
                         min_en_share, pool_manifest, salt, exclusion_hashes)
    return chosen, manifest


def _row(r: dict, split: str, stratum: str, group: str, p: SampleParams) -> dict:
    return {
        "article_id": r["article_id"], "title": r.get("title") or "", "body": r["body"],
        "language": r["language"], "split": split, "stratum": stratum, "pool": r["_pool"],
        "group_id": group,
        "silver": {c: r[c] for c in PRIVATE_META_COLS if c in r and r[c] is not None},
        "source": r.get("source"), "year": _year(r), "word_count": r.get("word_count"),
        "stratum_source_col": p.stratum_col,
        "label_provenance": "silver_or_rule_stratum_not_gold",
    }


def _manifest(chosen, accepted, rejected, params, quotas, rep, shortfalls, lang_shortfalls,
              min_en_share, pool_manifest, salt, exclusion_hashes) -> dict:
    pop = (pool_manifest or {}).get("population_eligible", {})
    cells: dict[str, dict] = {}
    for split in ("pilot", "test"):
        for st in STRATA:
            for pool in POOLS:
                req = quotas[split][st][pool]
                got = [c for c in chosen if (c["split"], c["stratum"], c["pool"]) == (split, st, pool)]
                cells[f"{split}|{st}|{pool}"] = {
                    "requested": req, "selected": len(got),
                    "en": sum(1 for c in got if c["language"] == "en"),
                    "bn": sum(1 for c in got if c["language"] == "bn"),
                    "other_language": sum(1 for c in got if c["language"] not in ("en", "bn"))}
    # populations + approximate inclusion probabilities per (pool, stratum, language)
    incl: dict[str, dict] = {}
    for pool in POOLS:
        for st in STRATA:
            for lang in ("bn", "en"):
                key = f"{pool}|{st}|{lang}"
                n_p = sum(1 for c in chosen if (c["split"], c["stratum"], c["pool"], c["language"])
                          == ("pilot", st, pool, lang))
                n_t = sum(1 for c in chosen if (c["split"], c["stratum"], c["pool"], c["language"])
                          == ("test", st, pool, lang))
                N = pop.get(key)
                if N is None and not pool_manifest:
                    N_note = "unknown (no pool manifest)"
                else:
                    N_note = None
                N = N if N is not None else (None if not pool_manifest else 0)
                incl[key] = {
                    "population_eligible": N, "n_pilot": n_p, "n_test": n_t,
                    "pi_pilot_approx": (n_p / N) if N else None,
                    "pi_test_approx": (n_t / (N - n_p)) if N and N - n_p > 0 else None,
                    "weight_pilot": (N / n_p) if N and n_p else None,
                    "weight_test": ((N - n_p) / n_t) if N and n_t and N - n_p > 0 else None,
                    **({"note": N_note} if N_note else {})}
    shares: dict[str, Any] = {}
    for split in ("pilot", "test", "all"):
        rows = [c for c in chosen if split == "all" or c["split"] == split]
        n = len(rows)
        shares[split] = {"n": n, "en": sum(1 for c in rows if c["language"] == "en"),
                         "bn": sum(1 for c in rows if c["language"] == "bn"),
                         "en_share": (sum(1 for c in rows if c["language"] == "en") / n) if n else None}
        for pool in POOLS:
            sub = [c for c in rows if c["pool"] == pool]
            shares[split][pool] = {"n": len(sub), "en": sum(1 for c in sub if c["language"] == "en")}
    mix = {split: {"source": dict(sorted(Counter(c["source"] for c in chosen if c["split"] == split).items())),
                   "year": dict(sorted(Counter(c["year"] for c in chosen if c["split"] == split).items())),
                   "word_count_median": _median([c["word_count"] for c in chosen
                                                 if c["split"] == split and c["word_count"]])}
           for split in ("pilot", "test")}
    sel_hashes = [{"hid": _salted(salt, c["article_id"]), "split": c["split"], "pool": c["pool"],
                   "stratum": c["stratum"], "language": c["language"], "source": c["source"],
                   "year": c["year"],
                   "pi_approx": incl[f"{c['pool']}|{c['stratum']}|{c['language']}"][
                       "pi_pilot_approx" if c["split"] == "pilot" else "pi_test_approx"]}
                  for c in sorted(chosen, key=lambda x: (x["split"], x["article_id"]))]
    in_excl = (sum(1 for s in sel_hashes if s["hid"] in exclusion_hashes)
               if exclusion_hashes is not None else None)
    return {
        "schema_version": SCHEMA_VERSION, "release": "gold300-v0.3-pilot-test",
        "seed": params.seed,
        "inputs": [{"path": Path(p).name, "pool": pool, "sha256": sha256_file(p)}
                   for pool, ps in (("rule_accepted", accepted), ("rule_rejected", rejected)) for p in ps],
        "pool_build_manifest_summary": _pool_summary(pool_manifest),
        "params": asdict(params), "quotas": quotas,
        "language_policy": {
            "min_en_share_per_cell": min_en_share,
            "rule": "per (split, stratum, pool) cell: >= ceil(min_en_share*quota) English articles where "
                    "available; shortfall filled with Bengali and reported in language_shortfalls "
                    "(PROPOSED; corpus is 98.4% Bengali so English is deliberately over-sampled; "
                    "use weight_* for population estimates)"},
        "versions": lib_versions(), "sampler_report": {k: (dict(v) if isinstance(v, Counter) else v)
                                                       for k, v in rep.items()},
        "per_cell": cells, "n_selected": {s: sum(1 for c in chosen if c["split"] == s)
                                         for s in ("pilot", "test")},
        "shortfalls": shortfalls, "language_shortfalls": lang_shortfalls,
        "language_shares": shares, "source_year_mix": mix,
        "inclusion": incl,
        "inclusion_note": "pi = n_selected / eligible population of the (pool, stratum, language) cell after "
                          "exclusions; APPROXIMATE (ignores the over-sample->dedup->group filters, treats them "
                          "as random). test pi uses population minus pilot picks. Strata are rule-derived "
                          "sampling aids, not labels; per-article gold labels do not exist yet.",
        "selected_articles": sel_hashes,
        "selected_hashes_found_in_exclusion_list": in_excl,
        "selection_id_sha256": sha256_text("\n".join(sorted(f"{c['split']}:{c['article_id']}"
                                                            for c in chosen))),
        "notes": "No article text and no gold labels in this file. Strata/pools are private from annotators.",
    }


def _median(v: list) -> float | None:
    v = sorted(v)
    return None if not v else float(v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)


def _pool_summary(pm: dict | None) -> dict | None:
    if not pm:
        return None
    keys = ("seed", "params", "inputs", "waterfall", "independent_rule_counts", "excluded_id_sources",
            "excluded_ids_union", "excluded_ids_found_in_corpus", "excluded_suffixes",
            "excluded_body_hashes", "excluded_urls", "silver_sentence_set_size", "population_eligible",
            "drawn", "candidates_after_overlap_checks", "candidate_removals", "stratum_rules",
            "pool_files_sha256")
    return {k: pm[k] for k in keys if k in pm}


def run(pools_dir: str, private_out: str, manifest_out: str, exclusions: str | None, seed: int,
        min_en_share: float, quotas_path: str | None = None) -> dict:
    pools, priv = Path(pools_dir), Path(private_out)
    pm_path = pools / "pool_build_manifest_PRIVATE.json"
    pool_manifest = json.loads(pm_path.read_text()) if pm_path.exists() else None
    salt_file = pools / "release_salt_PRIVATE.txt"
    release_salt = salt_file.read_text().strip() if salt_file.exists() else "gold300"
    excl_hashes = None
    if exclusions and Path(exclusions).exists():
        excl_hashes = set(json.loads(Path(exclusions).read_text())["excluded_article_id_hashes"])
    quotas = json.loads(Path(quotas_path).read_text()) if quotas_path else None
    rows, man = sample_v03([str(pools / "pool_rule_accepted.parquet")],
                           [str(pools / "pool_rule_rejected.parquet")], SampleParams(seed=seed), quotas,
                           min_en_share, pool_manifest, release_salt, excl_hashes)
    priv.mkdir(parents=True, exist_ok=True)
    write_jsonl(priv / "selection_PRIVATE.jsonl", rows)
    write_json(priv / "selection_manifest_full_PRIVATE.json", man)
    write_json(manifest_out, man)
    exp = []
    for split in ("pilot", "test"):
        if any(r["split"] == split for r in rows):
            exp.append(export_mod.write_export(str(priv / "selection_PRIVATE.jsonl"), split,
                                               str(priv / f"annotator_{split}"),
                                               str(priv / "keys" / f"key_{split}_PRIVATE.json"),
                                               seed, release_salt + ":export"))
    here = Path(__file__).parent
    for split in ("pilot", "test"):
        d = priv / f"annotator_{split}"
        if d.exists():
            for f in ("GUIDELINES.md", "GUIDELINES_v03_ADDENDUM.md"):
                if (here / f).exists():
                    shutil.copy(here / f, d / f)
    man["_exports"] = exp
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.gold300.sampling_v03")
    ap.add_argument("--pools-dir", required=True)
    ap.add_argument("--private-out", required=True, help="PRIVATE dir for selection/exports/keys")
    ap.add_argument("--manifest-out", required=True, help="NON-private manifest (no text)")
    ap.add_argument("--exclusions", help="exclusion JSON written by build_pools")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--min-en-share", type=float, default=DEFAULT_MIN_EN_SHARE)
    ap.add_argument("--quotas")
    a = ap.parse_args(argv)
    m = run(a.pools_dir, a.private_out, a.manifest_out, a.exclusions, a.seed, a.min_en_share, a.quotas)
    print("selected", m["n_selected"], "en_share", m["language_shares"]["all"]["en_share"])
    for s in m["shortfalls"]:
        print("SHORTFALL", s)
    for s in m["language_shortfalls"]:
        print("EN-SHORTFALL", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
