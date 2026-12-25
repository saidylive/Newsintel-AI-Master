"""Shared constants + IO helpers for Gold-300 (stdlib + pandas only)."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "gold300-0.1"
GOLD_PROVENANCE = "human_gold"

# Headline types = what the event classifier supports today.
SUPPORTED_TYPES: tuple[str, ...] = ("accident", "disaster", "crime")
EXTENSION_TYPES: tuple[str, ...] = ("crop_report",)
ALL_TYPES: tuple[str, ...] = SUPPORTED_TYPES + EXTENSION_TYPES
STRATA: tuple[str, ...] = ALL_TYPES + ("non_target",)
POOLS: tuple[str, ...] = ("rule_accepted", "rule_rejected")

# Mirrors ml/models/named_entity_recognition/schema.py::ENTITY_TYPES and
# ml/models/relation_extraction/schema.py::RELATIONS (a test keeps them in sync).
ENTITY_TYPES: tuple[str, ...] = (
    "PERSON", "ORG", "LOCATION", "DATE", "NUMBER", "QUANTITY", "VEHICLE", "CROP",
    "DISASTER_TYPE", "CRIME_TYPE", "FACILITY",
)
RELATIONS: tuple[str, ...] = (
    "NO_RELATION", "OCCURRED_IN", "OCCURRED_ON", "INVOLVES_PERSON", "INVOLVES_ORG",
    "INVOLVES_VEHICLE", "HAS_DEATH_COUNT", "HAS_INJURY_COUNT", "HAS_DAMAGE_COUNT",
    "HAS_AFFECTED_COUNT", "HAS_CROP", "HAS_PRODUCTION_AMOUNT", "HAS_CRIME_TYPE",
    "HAS_DISASTER_TYPE", "ARRESTED_BY", "REPORTED_BY", "LOCATED_IN", "PART_OF", "ALIAS_OF",
)
COUNT_FIELDS: tuple[str, ...] = ("death_count", "injury_count", "affected_count")

# Whitelist for the blinded annotator-facing export (anything else is a leak).
ANNOTATOR_EXPORT_KEYS: frozenset[str] = frozenset({
    "article_id", "title", "body", "language", "event_present", "event_types",
    "location", "event_date", "counts", "evidence_spans", "entities", "relations", "notes",
})


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean(v: Any) -> Any:
    """NaN/NaT/numpy -> plain python (parquet round trip)."""
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return [_clean(x) for x in v.tolist()]
        if isinstance(v, np.generic):
            v = v.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read .jsonl / .json (list) / .parquet / .csv into a list of dicts."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".jsonl":
        with open(p, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{p}: expected a JSON list of records")
        return data
    import pandas as pd
    if suf == ".parquet":
        df = pd.read_parquet(p)
    elif suf == ".csv":
        df = pd.read_csv(p)
    else:
        raise ValueError(f"unsupported input format: {p}")
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")


def text_key(title: str | None, body: str | None) -> str:
    """Normalised text for exact dedup: NFC, casefold, whitespace collapsed."""
    t = unicodedata.normalize("NFC", f"{title or ''} \n {body or ''}")
    return re.sub(r"\s+", " ", t).strip().casefold()


_WORD = re.compile(r"\w+", re.UNICODE)


def shingles(text: str, k: int = 3) -> frozenset[int]:
    """Hashed word k-shingles (stable across runs: no builtin hash())."""
    words = _WORD.findall(text)
    if len(words) < k:
        words = words or [""]
        return frozenset({int(hashlib.md5(" ".join(words).encode()).hexdigest()[:12], 16)})
    return frozenset(
        int(hashlib.md5(" ".join(words[i:i + k]).encode()).hexdigest()[:12], 16)
        for i in range(len(words) - k + 1)
    )


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def detect_language(text: str) -> str:
    """Fallback only: 'bn' when >30% of letters are Bengali-block, else 'en'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    bn = sum(1 for c in letters if "\u0980" <= c <= "\u09ff")
    return "bn" if bn / len(letters) > 0.3 else "en"


def lib_versions() -> dict[str, str]:
    import platform
    import sys
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("pandas", "numpy", "pyarrow"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = "unavailable"
    return out
