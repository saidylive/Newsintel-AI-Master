"""One leakage-safe train/valid/test split, shared by every model.

Articles are clustered into near-duplicate groups (MinHash candidates, verified
by exact Jaccard over word shingles), and each *group* is assigned to a split by
hashing its id. Every training script, dataset builder and evaluator reads the
same table, so an article held out for one model is held out for all of them.

The table and its manifest live in ``data/generic/splits/``. The table is built
once and reused; if the files it was built from change, loading fails instead of
silently reshuffling.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
PARAMS = {
    "version": 1,
    "seed": 13,
    "ratios": [0.8, 0.1, 0.1],
    "shingle_words": 5,
    "jaccard_threshold": 0.8,
    "bands": 16,
    "rows_per_band": 4,
    "weak_label_articles": 2000,  # head of the cleaned corpus, used by NER weak labels
}


def normalize_text(text: str) -> str:
    """NFC, lower-case, punctuation removed, whitespace collapsed."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    # Drop punctuation by Unicode category; \W would also strip Bangla vowel signs.
    text = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def record_id(*parts: object) -> str:
    """Stable id for a dataset row, derived from its content."""
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def assign(key: str) -> str:
    """Deterministic split for a group key."""
    u = _hash64(f"{PARAMS['seed']}:{key}") / 2**64
    train, valid, _ = PARAMS["ratios"]
    return "train" if u < train else "valid" if u < train + valid else "test"


def near_duplicate_groups(ids: list[str], texts: list[str]) -> dict[str, str]:
    """id → group id (the smallest member id) for exact and near duplicates."""
    n_words, bands, per_band = (PARAMS[k] for k in ("shingle_words", "bands", "rows_per_band"))
    rng = np.random.default_rng(PARAMS["seed"])
    mult = rng.integers(1, 2**63, size=bands * per_band, dtype=np.uint64) * 2 + 1
    add = rng.integers(0, 2**63, size=bands * per_band, dtype=np.uint64)

    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    shingles: list[np.ndarray] = []
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for i, text in enumerate(texts):
        words = normalize_text(text).split()
        grams = {" ".join(words[k:k + n_words]) for k in range(max(1, len(words) - n_words + 1))}
        sh = np.unique(np.array([_hash64(g) for g in grams], dtype=np.uint64))
        shingles.append(sh)
        if not words:  # an empty body is not evidence of duplication
            continue
        signature = (sh[:, None] * mult + add).min(axis=0)
        for band in range(bands):
            key = (band, signature[band * per_band:(band + 1) * per_band].tobytes())
            members = buckets.setdefault(key, [])
            for j in members:
                a, b = find(i), find(j)
                if a == b:
                    continue
                shared = len(np.intersect1d(sh, shingles[j], assume_unique=True))
                if shared / (len(sh) + len(shingles[j]) - shared) >= PARAMS["jaccard_threshold"]:
                    parent[a] = b
            members.append(i)

    smallest: dict[int, str] = {}
    for i, aid in enumerate(ids):
        root = find(i)
        smallest[root] = min(smallest.get(root, aid), aid)
    return {aid: smallest[find(i)] for i, aid in enumerate(ids)}


def _staging_files(data_dir: Path) -> dict[str, list[Path]]:
    def real(pattern: str) -> list[Path]:
        return [p for p in sorted(data_dir.glob(pattern)) if "dryrun" not in p.stem.lower()]

    return {
        "prefilter": real("*02b_prefilter_results*.parquet")[:1],
        "cleaned": real("*02_cleaned*.parquet")[:1],
        "labelled": sorted({p for pat in ("*03_pass1_results.parquet", "s05*.parquet",
                                          "s06*.parquet", "s07*.parquet", "*pass2*.parquet")
                            for p in real(pat)}),
    }


def _corpus(data_dir: Path):
    """Every article any dataset can draw from, as (article_id, text) rows."""
    import pandas as pd

    files = _staging_files(data_dir)
    if not files["prefilter"]:
        raise FileNotFoundError(f"no 02b_prefilter_results parquet under {data_dir}")
    columns = ["article_id", "title", "body"]
    corpus = pd.read_parquet(files["prefilter"][0], columns=columns)

    wanted: set[str] = set()
    for p in files["labelled"]:
        frame = pd.read_parquet(p)
        if "article_id" in frame.columns:
            wanted |= set(frame["article_id"].dropna().astype(str))
    if files["cleaned"]:
        cleaned = pd.read_parquet(files["cleaned"][0], columns=columns)
        extra = wanted - set(corpus["article_id"].astype(str))
        corpus = pd.concat([corpus,
                            cleaned.head(PARAMS["weak_label_articles"]),
                            cleaned[cleaned["article_id"].astype(str).isin(extra)]],
                           ignore_index=True)

    corpus["article_id"] = corpus["article_id"].astype(str)
    corpus = corpus[~corpus["article_id"].str.contains("dryrun", case=False)]
    corpus = corpus.drop_duplicates("article_id").sort_values("article_id")
    # Compare bodies, since reprints often carry a new headline.
    text = corpus["body"].fillna("").where(corpus["body"].fillna("").str.strip() != "",
                                           corpus["title"].fillna(""))
    used = [p for group in files.values() for p in group]
    return corpus["article_id"].tolist(), text.tolist(), used


class ArticleSplits:
    """The shared article → (group, split) table."""

    def __init__(self, table: dict[str, tuple[str, str]], manifest: dict):
        self.table = table
        self.manifest = manifest

    @staticmethod
    def directory(root: Path) -> Path:
        return Path(root) / "data" / "generic" / "splits"

    @classmethod
    def load(cls, root: Path) -> ArticleSplits:
        import pandas as pd

        out = cls.directory(root)
        manifest = json.loads((out / "article_splits_manifest.json").read_text())
        if manifest["params"] != PARAMS:
            raise RuntimeError(f"split parameters changed since {out} was built; "
                               "delete it and retrain every model")
        data_dir = Path(root) / "data" / "staging"
        for name, digest in manifest["source_sha256"].items():
            p = data_dir / name
            if not p.exists() or file_sha256(p) != digest:
                raise RuntimeError(f"{name} changed since the splits were built; restore it, "
                                   f"or delete {out} and retrain every model")
        frame = pd.read_parquet(out / "article_splits.parquet")
        table = {r.article_id: (r.group_id, r.split) for r in frame.itertuples(index=False)}
        return cls(table, manifest)

    @classmethod
    def load_or_build(cls, root: Path) -> ArticleSplits:
        import pandas as pd

        out = cls.directory(root)
        if (out / "article_splits_manifest.json").exists():
            return cls.load(root)

        ids, texts, used = _corpus(Path(root) / "data" / "staging")
        print(f"splits, grouping near-duplicates across {len(ids):,} articles …")
        groups = near_duplicate_groups(ids, texts)
        frame = pd.DataFrame({"article_id": ids, "group_id": [groups[a] for a in ids]})
        frame["split"] = frame["group_id"].map(assign)

        out.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out / "article_splits.parquet", index=False)
        sizes = frame["group_id"].value_counts()
        manifest = {
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "params": PARAMS,
            "source_sha256": {p.name: file_sha256(p) for p in used},
            "table_sha256": file_sha256(out / "article_splits.parquet"),
            "articles": len(frame),
            "groups": int(len(sizes)),
            "articles_in_duplicate_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()),
            "split_counts": {s: int((frame["split"] == s).sum()) for s in SPLITS},
        }
        (out / "article_splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"splits, wrote {out}: {manifest['split_counts']}, "
              f"{manifest['articles_in_duplicate_groups']:,} articles in duplicate groups")
        table = {r.article_id: (r.group_id, r.split) for r in frame.itertuples(index=False)}
        return cls(table, manifest)

    def group_of(self, article_id: object) -> str:
        aid = str(article_id)
        return self.table.get(aid, (aid, ""))[0]

    def split_of(self, article_id: object) -> str:
        aid = str(article_id)
        return self.table[aid][1] if aid in self.table else assign(aid)

    def indices(self, article_ids) -> dict[str, np.ndarray]:
        """Row positions per split, for a sequence of article ids."""
        of = [self.split_of(a) for a in article_ids]
        out = {s: np.array([i for i, x in enumerate(of) if x == s], dtype=int) for s in SPLITS}
        empty = [s for s in SPLITS if not len(out[s])]
        if empty:
            raise RuntimeError(f"no rows fell in split(s) {empty}; the dataset is too small")
        return out


def purge_leaks(splits: dict[str, list[dict]], key, removable=lambda row: True) -> dict[str, int]:
    """Drop train/valid rows whose text also occurs in a later split (in place).

    Test wins over valid, and valid over train. Returns rows removed per split.
    """
    seen = {key(r) for r in splits["test"]}
    removed = {}
    for name in ("valid", "train"):
        kept = [r for r in splits[name] if not (removable(r) and key(r) in seen)]
        removed[name] = len(splits[name]) - len(kept)
        seen |= {key(r) for r in kept}
        splits[name] = kept
    return removed


def write_split_manifest(out_dir: Path, name: str, splits: dict[str, list[str]],
                         files: dict[str, Path] | None = None, **extra) -> Path:
    """Record which ids went where, plus hashes of the files holding them."""
    empty = [s for s, v in splits.items() if not v]
    if empty:
        raise RuntimeError(f"{name}: split(s) {empty} came out empty; check the source data "
                           "for heavy repetition")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    body = {
        "dataset": name,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "params": PARAMS,
        "counts": {s: len(v) for s, v in splits.items()},
        "file_sha256": {s: file_sha256(p) for s, p in (files or {}).items()},
        **extra,
        "ids": {s: [str(i) for i in v] for s, v in splits.items()},
    }
    path = out_dir / f"{name}_split_manifest.json"
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    print(f"splits, manifest → {path}")
    return path
