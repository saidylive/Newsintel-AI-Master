"""Build the PREPARATION package for the independent Bengali news NER gold subset.

Nothing here labels anything. Stratification by weak-dictionary presence uses the dictionaries of
``prepare_ner_dataset.py`` ONLY to choose sentences; no dictionary/model/silver tag is exported.

    python -m ml.evaluation.bn_ner_gold build --root R --private-dir P --public-dir D --gold300-selection SEL.jsonl
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import random
import re
import secrets
import zlib
from pathlib import Path

from ml.evaluation.bn_ner_gold.common import (BN_RE, SENT_SPLIT_RE, jaccard, norm, opaque_id, read_jsonl, sha256_file,
                                              shingles, tokenize, word_tokens, write_conll, write_json, write_jsonl)

DEFAULT_SOURCES = ("bdnews24", "bdpratidin", "prothomalo")
BANGLA_SUFFIX_MAX = 3
DEFAULTS = dict(seed=20260401, per_cell=50, min_tokens=8, max_tokens=60, frame_articles_per_source=4000,
                min_article_words=40, max_article_words=2000, near_dup_threshold=0.8, shingle_k=5, min_bn_word_frac=0.8)


def load_weak_dicts(prepare_ner_py: str | Path) -> dict[str, list[str]]:
    """Read WEAK_DICTS from the notebook-script source via ast (the file cannot be imported)."""
    tree = ast.parse(Path(prepare_ner_py).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "WEAK_DICTS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("WEAK_DICTS not found")


def _match(token: str, entry: str) -> bool:
    token, entry = norm(token.lower()), norm(entry.lower())
    return token == entry or (token.startswith(entry) and 0 < len(token) - len(entry) <= BANGLA_SUFFIX_MAX)


def has_dict_hit(tokens: list[str], weak: dict[str, list[str]]) -> bool:
    return any(_match(t, e) for t in tokens for es in weak.values() for e in es)


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def hashed_shingles(tokens: list[str], k: int) -> frozenset[int]:
    return frozenset(_h(s) for s in shingles(word_tokens(tokens), k))


class ShingleIndex:
    def __init__(self):
        self.sets: list[frozenset[int]] = []
        self.inv: dict[int, list[int]] = collections.defaultdict(list)

    def add(self, s: frozenset[int]) -> None:
        i = len(self.sets)
        self.sets.append(s)
        for h in s:
            self.inv[h].append(i)

    def near_dup(self, s: frozenset[int], thr: float) -> bool:
        if not s:
            return False
        cnt = collections.Counter(i for h in s for i in self.inv.get(h, ()))
        for i, c in cnt.items():
            o = self.sets[i]
            if c / (len(s) + len(o) - c) >= thr:
                return True
        return False


def split_sentences(body: str) -> list[str]:
    return [x.strip() for x in SENT_SPLIT_RE.split(body) if x.strip()]


def build(articles, excluded_ids: set[str], ner_rows: list[dict], weak: dict[str, list[str]], *, salt: str,
          sources=DEFAULT_SOURCES, get_bodies=None, **kw) -> dict:
    """articles: DataFrame(article_id, source, language, word_count[, body]).
    get_bodies(list_of_ids) -> {id: body}; defaults to the ``body`` column (the CLI passes a lazy parquet reader)."""
    P = {**DEFAULTS, **kw}
    if get_bodies is None:
        _b = dict(zip(articles["article_id"], articles["body"]))
        get_bodies = lambda ids: {i: _b[i] for i in ids}  # noqa: E731
    rng = random.Random(P["seed"])
    k, thr = P["shingle_k"], P["near_dup_threshold"]
    excl_suffix = {i.split("__")[-1] for i in excluded_ids}

    train_idx = ShingleIndex()
    for r in ner_rows:
        train_idx.add(hashed_shingles(r["tokens"], k))

    bn = articles[articles["language"] == "bn"]
    n_bn = len(bn)
    dup_ids = set(bn["article_id"][bn["article_id"].duplicated(keep=False)])
    ex = {"bn_articles": n_bn, "duplicated_article_id_rows": len(dup_ids), "excluded_id_table_ids": len(excluded_ids)}
    m_excl = bn["article_id"].isin(excluded_ids)
    m_suffix = bn["article_id"].str.split("__").str[-1].isin(excl_suffix) & ~m_excl
    m_dup = bn["article_id"].isin(dup_ids) & ~m_excl & ~m_suffix
    m_len = ((bn["word_count"] < P["min_article_words"]) | (bn["word_count"] > P["max_article_words"])) & ~m_excl & ~m_suffix & ~m_dup
    ex.update(excluded_by_id=int(m_excl.sum()), excluded_by_id_suffix=int(m_suffix.sum()),
              excluded_duplicated_id=int(m_dup.sum()), excluded_article_length=int(m_len.sum()))
    elig = bn[~(m_excl | m_suffix | m_dup | m_len)]
    ex["eligible_bn_articles"] = len(elig)

    cells = {(s, d): [] for s in sources for d in ("dict_hit", "no_dict")}
    pop = {}
    frame_info = {}
    for s in sources:
        e = elig[elig["source"] == s]
        N = len(e)
        M = min(N, P["frame_articles_per_source"])
        pop[s] = {"eligible_articles": N, "frame_articles_drawn": M}
        idx = rng.sample(range(N), M) if M < N else list(range(N))
        sub = e.iloc[sorted(idx)]
        nsent = collections.Counter()
        bodies = get_bodies(list(sub["article_id"]))
        for aid in sub["article_id"]:
            body = bodies[aid]
            for si, sent in enumerate(split_sentences(body)):
                toks = tokenize(sent)
                nsent["all"] += 1
                if not (P["min_tokens"] <= len(toks) <= P["max_tokens"]):
                    nsent["len_out_of_range"] += 1
                    continue
                w = word_tokens(toks)
                if len(w) < 6 or sum(1 for t in w if BN_RE.search(t)) / len(w) < P["min_bn_word_frac"]:
                    nsent["not_bengali_enough"] += 1
                    continue
                cells[(s, "dict_hit" if has_dict_hit(toks, weak) else "no_dict")].append((aid, si, toks))
        frame_info[s] = dict(nsent)

    sel_idx = ShingleIndex()
    taken_articles: set[str] = set()
    rows, key = [], []
    cell_stats = {}
    rej = collections.Counter()
    for (s, d), cand in cells.items():
        by_art = collections.defaultdict(list)
        for c in cand:
            by_art[c[0]].append(c)
        F_art = len(by_art)
        order = list(cand)
        rng.shuffle(order)
        got = []
        for aid, si, toks in order:
            if len(got) >= P["per_cell"]:
                break
            if aid in taken_articles:
                continue
            sh = hashed_shingles(toks, k)
            if train_idx.near_dup(sh, thr):
                rej["near_dup_of_ner_train_valid_test"] += 1
                continue
            if sel_idx.near_dup(sh, thr):
                rej["near_dup_within_selection"] += 1
                continue
            taken_articles.add(aid)
            sel_idx.add(sh)
            kk = len(by_art[aid])
            M, N = pop[s]["frame_articles_drawn"], pop[s]["eligible_articles"]
            pi = (M / N) * (P["per_cell"] / F_art) * (1 / kk)
            got.append((aid, si, toks, pi))
        cell_stats[f"{s}|{d}"] = dict(frame_sentences=len(cand), frame_articles=F_art, requested=P["per_cell"],
                                       selected=len(got), shortfall=P["per_cell"] - len(got))
        for aid, si, toks, pi in got:
            rows.append({"sentence_id": opaque_id(salt, f"{aid}#{si}"), "tokens": toks, "tags": [""] * len(toks),
                         "annotator_id": "", "label_provenance": "", "notes": ""})
            key.append({"sentence_id": rows[-1]["sentence_id"], "article_id": aid, "sentence_index": si, "source": s,
                        "dict_stratum": d, "n_tokens": len(toks), "group_id": opaque_id(salt, aid, "G"),
                        "approx_inclusion_prob": pi, "label_provenance": "none_unannotated"})
    rng.shuffle(rows)  # export order is independent of stratum
    return {"export_rows": rows, "key": key, "exclusions": ex, "population": pop, "frame_sentence_counts": frame_info,
            "cell_stats": cell_stats, "selection_rejections": dict(rej), "params": P}


def main(argv=None) -> int:
    import pandas as pd
    ap = argparse.ArgumentParser(prog="python -m ml.evaluation.bn_ner_gold build")
    ap.add_argument("--root", required=True, help="corpus root holding data/staging, data/distill, data/generic/processed")
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-dir", required=True)
    ap.add_argument("--gold300-selection", help="private selection_PRIVATE.jsonl (article ids are excluded)")
    ap.add_argument("--prepare-ner", default="ml/preprocessing/prepare_ner_dataset.py")
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--per-cell", type=int, default=DEFAULTS["per_cell"])
    a = ap.parse_args(argv)
    root, priv, pub = Path(a.root), Path(a.private_dir), Path(a.public_dir)
    priv.mkdir(parents=True, exist_ok=True)
    pub.mkdir(parents=True, exist_ok=True)
    art_p = root / "data/staging/02_cleaned_articles.parquet"
    arts = pd.read_parquet(art_p, columns=["article_id", "source", "language", "word_count"])

    def get_bodies(ids):
        import pyarrow.dataset as ds
        t = ds.dataset(art_p).to_table(columns=["article_id", "body"], filter=ds.field("article_id").isin(ids))
        return dict(zip(t.column("article_id").to_pylist(), t.column("body").to_pylist()))
    excl, excl_src = set(), {}
    for rel in ["03_pass1_results", "04_pass1_filtered", "05_pass2_accident", "06_pass2_disaster", "07_pass2_crop_report",
                "07_pass2_crop_report_dryrun", "07b_pass2_crime", "07b_pass2_crime_dryrun", "08_verified_events", "09_located_events"]:
        p = root / "data/staging" / f"{rel}.parquet"
        if p.exists():
            ids = set(pd.read_parquet(p, columns=["article_id"])["article_id"]); excl |= ids; excl_src[rel] = len(ids)
    for rel in ["task1_relevance_dataset", "task2_eventtype_dataset", "task3_evidence_dataset", "task4_metric_dataset"]:
        p = root / "data/distill" / f"{rel}.parquet"
        if p.exists():
            ids = set(pd.read_parquet(p, columns=["article_id"])["article_id"]); excl |= ids; excl_src[rel] = len(ids)
    for sp in ("train", "valid", "test"):
        p = root / f"data/generic/processed/evidence_{sp}.jsonl"
        if p.exists():
            ids = {json.loads(l)["document_id"] for l in open(p, encoding="utf-8") if l.strip()}; excl |= ids; excl_src[f"evidence_{sp}"] = len(ids)
    if a.gold300_selection:
        ids = {r["article_id"] for r in read_jsonl(a.gold300_selection)}; excl |= ids; excl_src["gold300_selection"] = len(ids)
    ner = []
    for sp in ("train", "valid", "test"):
        ner += read_jsonl(root / f"data/generic/processed/ner_{sp}.jsonl")
    weak = load_weak_dicts(a.prepare_ner)
    salt = secrets.token_hex(16)
    res = build(arts, excl, ner, weak, salt=salt, get_bodies=get_bodies, seed=a.seed, per_cell=a.per_cell)
    (priv / "release_salt_PRIVATE.txt").write_text(salt, encoding="utf-8")
    write_jsonl(priv / "annotator_export" / "bn_ner_annotator.jsonl", res["export_rows"])
    write_conll(priv / "annotator_export" / "bn_ner_annotator.conll", res["export_rows"])
    write_json(priv / "key_PRIVATE.json", res["key"])
    pubm = {"schema_version": "bn-news-ner-gold-0.1", "status": "PREPARED_UNANNOTATED: no human annotation exists",
            "seed": res["params"]["seed"], "params": res["params"],
            "inputs_sha256": {"02_cleaned_articles.parquet": sha256_file(art_p)},
            "exclusion_id_tables": excl_src, "exclusions": res["exclusions"], "population": res["population"],
            "frame_sentence_counts": res["frame_sentence_counts"], "cell_stats": res["cell_stats"],
            "selection_rejections": res["selection_rejections"], "n_ner_reference_sentences": len(ner),
            "n_selected": len(res["export_rows"]),
            "selected_sentence_id_hashes_sha256": __import__("hashlib").sha256("\n".join(sorted(r["sentence_id"] for r in res["export_rows"])).encode()).hexdigest(),
            "inclusion_probability_note": "approx_inclusion_prob = (frame articles / eligible articles) x (n_cell / frame articles with a qualifying sentence in cell) x (1 / qualifying sentences of that article in cell); ignores near-duplicate rejections; stored in the private key only",
            "note": "sentence ids in the export are salted opaque hashes; salt and article-id mapping are private"}
    write_json(pub / "subset_manifest.json", pubm)
    print(json.dumps({"selected": len(res["export_rows"]), "cells": res["cell_stats"], "exclusions": res["exclusions"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
