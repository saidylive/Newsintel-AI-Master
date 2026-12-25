"""Build the Gold-300 accepted/rejected candidate pools from the REAL corpus (v0.3).

    python -m ml.evaluation.gold300.build_pools \
        --root <dir containing data/staging, data/distill, data/generic, data/llm_calls> \
        --out  <PRIVATE dir>  --exclusions-out research_reports/preprint_v0.3/manifests/gold300_exclusions.json \
        --seed 20260101

Outputs (``--out`` is PRIVATE: it holds article text):
  pool_rule_accepted.parquet / pool_rule_rejected.parquet   (existing sampling input format:
      article_id, title, body, language, candidate_stratum + source/published_at/word_count/...)
  pool_build_manifest_PRIVATE.json     (cell populations, draw sizes, per-filter counts)
  release_salt_PRIVATE.txt             (per-release salt; reused when the file already exists)
and, NON-private, the exclusion list (salted id hashes + body hashes, no text).

``candidate_stratum`` is a RULE-DERIVED SAMPLING AID, never a label:
  accepted pool  (prefilter kept=True):
      keyword_hits has exactly one target type            -> that type
      several types                                       -> embedding_top_type if it is one of them,
                                                             else a seeded hash tie-break
      no keyword type but embedding_hits                  -> same rule on embedding_hits
      no type signal at all                               -> non_target
  rejected pool (kept=False): embedding_top_type if embedding_top_score >= language threshold -
      NEAR_MISS_MARGIN (threshold 0.60 en / 0.72 bn, 0.10 margin = PROPOSED), else non_target.
Annotators check every stratum; strata are never gold.

Training-overlap exclusions (what CAN be checked at corpus scale vs only on candidates) are
documented in ``EXCLUSION_NOTES`` and written to the exclusion file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import secrets
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ml.evaluation.gold300.common import (
    POOLS, STRATA, sha256_file, write_json, lib_versions,
)

TARGET_TYPES: tuple[str, ...] = ("accident", "disaster", "crime", "crop_report")
LANG_THRESHOLD = {"en": 0.60, "bn": 0.72}   # prefilter cosine thresholds (02b_prefilter_report.json)
NEAR_MISS_MARGIN = 0.10                      # PROPOSED
MIN_WORDS, MAX_WORDS = 50, 1000              # MAX_WORDS PROPOSED (annotation feasibility)
DEFAULT_PER_CELL_NEED = 30                   # 5 pilot + 25 test
OVERSAMPLE_BN, OVERSAMPLE_EN = 600, 200      # candidates drawn per (pool, stratum, language)

EXCLUSION_NOTES = {
    "checked_corpus_wide": [
        "article_id in any training/validation/test/teacher table (03, 04, 05, 06, 07, 07b, 08, 09, "
        "distill task1-4, evidence_{train,valid,test}.jsonl document_id, llm_calls.jsonl)",
        "id hash-suffix (text after the last '__') shared with any of those (cross-prefix duplicates)",
        "body_hash and url equal to those of any excluded article",
        "article_ids occurring more than once in the cleaned corpus (ambiguous provenance)",
    ],
    "checked_on_candidates_only": [
        "5-word-shingle Jaccard >= 0.8 against every excluded article body (near-duplicate)",
        "3-word-shingle Jaccard >= 0.4 against every excluded article body (PROPOSED proxy for "
        "'incident sibling'; same grouping threshold as ml.evaluation.gold300.sampling)",
        "exact normalised-sentence overlap with NER (newsintel_silver, weak_dict), RE (newsintel_silver) "
        "and evidence (newsintel) training sentences, which carry no article ids",
    ],
    "cannot_be_checked": [
        "the incident table (11_incidents_*.parquet) is NOT in the intake: incident membership of "
        "excluded articles is unknown; only text-similarity siblings are caught",
        "near-duplicates are not computed across the whole 685k corpus, only for the drawn candidates; "
        "a selected article could still be a near-duplicate of a non-excluded article (handled by the "
        "sampler's within-selection dedup/grouping)",
        "NER weak_dict / newsintel_silver and RE newsintel_silver rows have no article id; "
        "sentence-level exact matches are caught, paraphrases/partial sentences are not",
        "WikiANN / DocRED / FEVER / HotpotQA training text is external and not compared with news articles",
        "pre-trained XLM-R pre-training data may contain these news articles (unknowable)",
    ],
}

BAD_LINES: Counter = Counter()
_TOK = re.compile(r"[\w\u0980-\u09ff]+", re.UNICODE)
_SENT_SPLIT = re.compile(r"(?<=[\u0964.?!])\s+|\n+")
_NORM = re.compile(r"[\W_]+", re.UNICODE)


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def shingle_set(text: str, k: int) -> frozenset[int]:
    w = _TOK.findall(text)
    if len(w) < k:
        return frozenset({_h64(" ".join(w))}) if w else frozenset()
    return frozenset(_h64(" ".join(w[i:i + k])) for i in range(len(w) - k + 1))


def jacc(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def norm_sentence(s: str) -> str:
    return _NORM.sub("", s.casefold())


def salted(salt: str, s: str, n: int = 16) -> str:
    return hashlib.sha256(f"{salt}:{s}".encode()).hexdigest()[:n]


def suffix_of(article_id: str) -> str:
    return article_id.rsplit("__", 1)[-1]


# ------------------------------------------------------------------ strata
def accepted_stratum(kw: list[str], eh: list[str], top: str | None, aid: str, seed: int) -> tuple[str, str]:
    for label, hits in (("keyword", kw), ("embedding", eh)):
        h = [t for t in TARGET_TYPES if t in set(hits)]
        if len(h) == 1:
            return h[0], f"{label}_single"
        if len(h) > 1:
            if top in h:
                return top, f"{label}_multi_embedding_top"
            idx = int(hashlib.sha256(f"{seed}:{aid}".encode()).hexdigest(), 16) % len(h)
            return h[idx], f"{label}_multi_hash_tiebreak"
    return "non_target", "no_type_signal"


def rejected_stratum(top: str, score: float, lang: str, margin: float = NEAR_MISS_MARGIN) -> tuple[str, str]:
    if top in TARGET_TYPES and score >= LANG_THRESHOLD[lang] - margin:
        return top, "near_miss"
    return "non_target", "low_score"


# ------------------------------------------------------------------ id sources
def _ids_from_parquet(p: Path, col: str = "article_id") -> set[str]:
    import pandas as pd
    return set(pd.read_parquet(p, columns=[col])[col].astype(str))


def _ids_from_jsonl(p: Path, key: str) -> set[str]:
    out = set()
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    v = json.loads(line).get(key)
                except json.JSONDecodeError:  # truncated/concatenated log line: skip (counted)
                    BAD_LINES[str(p)] += 1
                    continue
                if v:
                    out.add(str(v))
    return out


def collect_excluded_ids(root: Path) -> dict[str, set[str]]:
    """source name -> ids. Missing files are recorded as empty (and reported by the caller)."""
    st, di, ge, ll = root / "staging", root / "distill", root / "generic" / "processed", root / "llm_calls"
    src: dict[str, set[str]] = {}
    for name in ("03_pass1_results", "04_pass1_filtered", "05_pass2_accident", "06_pass2_disaster",
                 "07_pass2_crop_report", "07_pass2_crop_report_dryrun", "07b_pass2_crime",
                 "07b_pass2_crime_dryrun", "08_verified_events", "09_located_events"):
        p = st / f"{name}.parquet"
        src[name] = _ids_from_parquet(p) if p.exists() else set()
    for p in sorted(st.glob("11_incidents*.parquet")):
        src[p.stem] = _ids_from_parquet(p)  # absent from the v0.3 intake (documented in EXCLUSION_NOTES)
    for name in ("task1_relevance_dataset", "task2_eventtype_dataset", "task3_evidence_dataset",
                 "task4_metric_dataset"):
        p = di / f"{name}.parquet"
        src[name] = _ids_from_parquet(p) if p.exists() else set()
    for split in ("train", "valid", "test"):
        p = ge / f"evidence_{split}.jsonl"
        src[f"evidence_{split}.jsonl"] = _ids_from_jsonl(p, "document_id") if p.exists() else set()
    p = ll / "llm_calls.jsonl"
    src["llm_calls.jsonl"] = _ids_from_jsonl(p, "article_id") if p.exists() else set()
    return src


def collect_silver_sentences(root: Path, min_len: int = 15) -> set[str]:
    """Normalised sentences of id-less news-derived training rows (NER/RE/evidence)."""
    ge = root / "generic" / "processed"
    out: set[str] = set()

    def add(s: str) -> None:
        n = norm_sentence(s)
        if len(n) >= min_len:
            out.add(n)

    for split in ("train", "valid", "test"):
        for fn, picks in ((f"ner_{split}.jsonl", ("newsintel_silver", "weak_dict")),
                          (f"re_{split}.jsonl", ("newsintel_silver",)),
                          (f"evidence_{split}.jsonl", ("newsintel",))):
            p = ge / fn
            if not p.exists():
                continue
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("source") not in picks:
                        continue
                    if "tokens" in r:
                        add(" ".join(r["tokens"]))
                    elif "text" in r:
                        add(r["text"])
                    elif "sentence" in r:
                        add(r["sentence"])
    return out


# ------------------------------------------------------------------ main build
def build(root: str | Path, out: str | Path, exclusions_out: str | Path | None, seed: int,
          oversample_bn: int = OVERSAMPLE_BN, oversample_en: int = OVERSAMPLE_EN,
          margin: float = NEAR_MISS_MARGIN, max_words: int = MAX_WORDS) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq

    root, out = Path(root), Path(out)
    data = root / "data" if (root / "data").exists() else root
    out.mkdir(parents=True, exist_ok=True)
    corpus = data / "staging" / "02_cleaned_articles.parquet"
    pref = data / "staging" / "02b_prefilter_decisions.parquet"

    salt_file = out / "release_salt_PRIVATE.txt"
    if salt_file.exists():
        salt = salt_file.read_text().strip()
    else:
        salt = secrets.token_hex(16)
        salt_file.write_text(salt + "\n")

    meta = pq.read_table(corpus, columns=["article_id", "url", "source", "published_at", "language",
                                          "body_hash", "word_count"]).to_pandas()
    n_corpus = len(meta)
    dup_ids = set(meta.loc[meta.article_id.duplicated(keep=False), "article_id"])
    meta = meta[~meta.article_id.isin(dup_ids)].copy()
    meta["suffix"] = meta.article_id.map(suffix_of)

    srcs = collect_excluded_ids(data)
    union: set[str] = set().union(*srcs.values())
    in_corpus = meta[meta.article_id.isin(union)]
    ex_suffix = set(in_corpus.suffix) | {suffix_of(i) for i in union}
    ex_bodyhash = set(in_corpus.body_hash)
    ex_url = set(in_corpus.url.dropna())

    # --- waterfall (sequential) + independent per-rule counts
    steps: list[tuple[str, Any]] = [
        ("language_not_bn_en", ~meta.language.isin(["bn", "en"])),
        ("word_count_outside_range", (meta.word_count < MIN_WORDS) | (meta.word_count > max_words)),
        ("article_id_in_training_tables", meta.article_id.isin(union)),
        ("id_suffix_shared_with_training", meta.suffix.isin(ex_suffix)),
        ("body_hash_equal_to_training", meta.body_hash.isin(ex_bodyhash)),
        ("url_equal_to_training", meta.url.isin(ex_url)),
    ]
    waterfall = {"corpus_rows": n_corpus, "article_id_duplicated_in_corpus_removed": n_corpus - len(meta)}
    independent = {name: int(mask.sum()) for name, mask in steps}
    keep = pd.Series(True, index=meta.index)
    for name, mask in steps:
        newly = int((mask & keep).sum())
        waterfall[name] = newly
        keep &= ~mask
    elig = meta[keep].copy()
    waterfall["eligible_after_corpus_wide_exclusions"] = len(elig)

    pf = pd.read_parquet(pref)
    pf = pf[~pf.article_id.isin(dup_ids)]
    elig = elig.merge(pf, on="article_id", how="inner", validate="one_to_one")
    waterfall["eligible_with_prefilter_decision"] = len(elig)

    # --- strata
    strata, rules = [], []
    for aid, kept, kw, eh, top, sc, lang in zip(elig.article_id, elig.kept, elig.keyword_hits,
                                                elig.embedding_hits, elig.embedding_top_type,
                                                elig.embedding_top_score, elig.language):
        if kept:
            s, r = accepted_stratum(list(kw), list(eh), top, aid, seed)
        else:
            s, r = rejected_stratum(str(top), float(sc), lang, margin)
        strata.append(s)
        rules.append(r)
    elig["candidate_stratum"], elig["stratum_rule"] = strata, rules
    elig["pool"] = elig.kept.map({True: "rule_accepted", False: "rule_rejected"})

    # --- populations and over-sampled draws
    pops: dict[str, int] = {}
    draws: list[str] = []
    cell_ids: dict[tuple[str, str, str], list[str]] = {}
    for (pool, st, lang), g in elig.groupby(["pool", "candidate_stratum", "language"]):
        ids = sorted(g.article_id)
        pops[f"{pool}|{st}|{lang}"] = len(ids)
        n = oversample_bn if lang == "bn" else oversample_en
        pick = ids if len(ids) <= n else random.Random(f"{seed}:draw:{pool}:{st}:{lang}").sample(ids, n)
        cell_ids[(pool, st, lang)] = sorted(pick)
        draws.extend(pick)
    cand_set = set(draws)

    # --- read bodies: candidates + excluded articles present in the corpus
    need = cand_set | set(in_corpus.article_id)
    tbl = pq.read_table(corpus, columns=["article_id", "title", "body"],
                        filters=[("article_id", "in", sorted(need))]).to_pandas()
    tbl = tbl.drop_duplicates("article_id").set_index("article_id")

    # --- near-duplicate / sibling / sentence-overlap checks of candidates against excluded text
    ex_ids_in_corpus = sorted(set(in_corpus.article_id) & set(tbl.index))
    idx5: dict[int, list[int]] = defaultdict(list)
    idx3: dict[int, list[int]] = defaultdict(list)
    sh5, sh3 = [], []
    for j, aid in enumerate(ex_ids_in_corpus):
        t = f"{tbl.at[aid, 'title'] or ''} {tbl.at[aid, 'body'] or ''}"
        a, b = shingle_set(t, 5), shingle_set(t, 3)
        sh5.append(a)
        sh3.append(b)
        for g in a:
            idx5[g].append(j)
        for g in b:
            idx3[g].append(j)
    silver_sents = collect_silver_sentences(data)
    max_df = 200

    def best(sh: frozenset, index: dict, store: list) -> float:
        hits: Counter = Counter()
        for g in sh:
            lst = index.get(g)
            if lst and len(lst) <= max_df:
                hits.update(lst)
        top = 0.0
        for j, c in hits.most_common(20):
            top = max(top, jacc(sh, store[j]))
        return top

    removed: dict[str, list[str]] = defaultdict(list)
    keep_ids: set[str] = set()
    for aid in sorted(cand_set):
        t = f"{tbl.at[aid, 'title'] or ''} {tbl.at[aid, 'body'] or ''}"
        if best(shingle_set(t, 5), idx5, sh5) >= 0.8:
            removed["near_duplicate_5w_jaccard_ge_0.8_of_training_article"].append(aid)
            continue
        if best(shingle_set(t, 3), idx3, sh3) >= 0.4:
            removed["incident_sibling_proxy_3w_jaccard_ge_0.4_of_training_article"].append(aid)
            continue
        body = tbl.at[aid, "body"] or ""
        if any(len(n) >= 15 and n in silver_sents for n in (norm_sentence(s) for s in _SENT_SPLIT.split(body))):
            removed["sentence_overlap_with_id_less_silver_training_rows"].append(aid)
            continue
        keep_ids.add(aid)

    final = elig[elig.article_id.isin(keep_ids)].copy()
    final["title"] = final.article_id.map(tbl["title"])
    final["body"] = final.article_id.map(tbl["body"])
    final["published_at"] = final.published_at.astype(str)
    cols = ["article_id", "title", "body", "language", "candidate_stratum", "stratum_rule", "source",
            "published_at", "word_count", "embedding_top_type", "embedding_top_score"]
    final["keyword_hits_str"] = final.keyword_hits.map(lambda a: ",".join(a))
    final["embedding_hits_str"] = final.embedding_hits.map(lambda a: ",".join(a))
    cols += ["keyword_hits_str", "embedding_hits_str"]
    paths = {}
    for pool in POOLS:
        d = final[final.pool == pool][cols].sort_values("article_id")
        p = out / f"pool_{pool}.parquet"
        d.to_parquet(p, index=False)
        paths[pool] = str(p)

    cand_cells: dict[str, int] = defaultdict(int)
    for r in final.itertuples():
        cand_cells[f"{r.pool}|{r.candidate_stratum}|{r.language}"] += 1
    drawn_cells = {f"{k[0]}|{k[1]}|{k[2]}": len(v) for k, v in cell_ids.items()}
    manifest = {
        "seed": seed, "versions": lib_versions(),
        "inputs": {"corpus_sha256": sha256_file(corpus), "prefilter_sha256": sha256_file(pref)},
        "params": {"near_miss_margin": margin, "lang_threshold": LANG_THRESHOLD, "min_words": MIN_WORDS,
                   "max_words": max_words, "oversample_bn": oversample_bn, "oversample_en": oversample_en},
        "waterfall": waterfall, "independent_rule_counts": independent,
        "excluded_id_sources": {k: len(v) for k, v in sorted(srcs.items())},
        "excluded_ids_union": len(union), "unparseable_jsonl_lines_skipped": dict(BAD_LINES), "excluded_ids_found_in_corpus": int(len(in_corpus)),
        "excluded_suffixes": len(ex_suffix), "excluded_body_hashes": len(ex_bodyhash),
        "excluded_urls": len(ex_url), "silver_sentence_set_size": len(silver_sents),
        "population_eligible": pops, "drawn": drawn_cells, "candidates_after_overlap_checks": dict(cand_cells),
        "candidate_removals": {k: len(v) for k, v in removed.items()},
        "pool_files": paths, "pool_files_sha256": {k: sha256_file(v) for k, v in paths.items()},
        "stratum_rules": __doc__.split("candidate_stratum`` is")[1].split("Annotators")[0].strip(),
    }
    write_json(out / "pool_build_manifest_PRIVATE.json", manifest)

    if exclusions_out:
        excl = {
            "release_salt_fingerprint_sha256_8": hashlib.sha256(salt.encode()).hexdigest()[:8],
            "hash_scheme": "sha256(salt + ':' + article_id)[:16]; salt is PRIVATE (release_salt_PRIVATE.txt); "
                           "the private key keeps the id mapping",
            "notes": EXCLUSION_NOTES,
            "counts": {"waterfall": waterfall, "independent_rule_counts": independent,
                       "excluded_id_sources": manifest["excluded_id_sources"],
                       "excluded_ids_union": len(union),
                       "excluded_ids_found_in_corpus": int(len(in_corpus)),
                       "candidate_removals": manifest["candidate_removals"]},
            "excluded_article_id_hashes": sorted(salted(salt, i) for i in union),
            "excluded_id_suffix_hashes": sorted(salted(salt, s) for s in ex_suffix),
            "excluded_body_hashes": sorted(ex_bodyhash),
            "candidate_removal_hashes": {k: sorted(salted(salt, i) for i in v) for k, v in removed.items()},
            "label": "ids/hashes only; no article text",
        }
        write_json(exclusions_out, excl)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.gold300.build_pools")
    ap.add_argument("--root", required=True, help="dir containing data/ (or the data dir itself)")
    ap.add_argument("--out", required=True, help="PRIVATE output dir (pool parquets hold article text)")
    ap.add_argument("--exclusions-out", help="non-private exclusion JSON path")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--oversample-bn", type=int, default=OVERSAMPLE_BN)
    ap.add_argument("--oversample-en", type=int, default=OVERSAMPLE_EN)
    ap.add_argument("--near-miss-margin", type=float, default=NEAR_MISS_MARGIN)
    ap.add_argument("--max-words", type=int, default=MAX_WORDS)
    a = ap.parse_args(argv)
    m = build(a.root, a.out, a.exclusions_out, a.seed, a.oversample_bn, a.oversample_en,
              a.near_miss_margin, a.max_words)
    print(json.dumps({k: m[k] for k in ("waterfall", "candidate_removals", "candidates_after_overlap_checks")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
