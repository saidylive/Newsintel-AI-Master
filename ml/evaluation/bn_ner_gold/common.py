"""Shared constants and helpers for the Bengali news NER gold subset.

The tokenizer is a verbatim copy of ``TOKEN_RE``/``tokenize`` in ``ml/preprocessing/prepare_ner_dataset.py``
(that file is a percent-format notebook that executes on import, so it cannot be imported). A test pins the
regex string so a drift is noticed.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

SCHEMA_VERSION = "bn-news-ner-gold-0.1"
GOLD_PROVENANCE = "human_gold"
ENTITY_TYPES: tuple[str, ...] = ("PERSON", "ORG", "LOCATION", "DATE", "NUMBER", "QUANTITY", "VEHICLE", "CROP",
                                 "DISASTER_TYPE", "CRIME_TYPE", "FACILITY")
LABELS: tuple[str, ...] = ("O",) + tuple(f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I"))
LABEL_SET = frozenset(LABELS)
# provenance vocabulary (a single field everywhere)
PROVENANCES = ("public_benchmark", "silver_llm", "rule_derived", "weak_dictionary", "human_gold")
# annotator ids that clearly are not people (hard refusal; a heuristic, not a guarantee)
FORBIDDEN_ID_WORDS = ("model", "llm", "gpt", "silver", "weak", "dict", "rule", "auto", "bot", "pred")

TOKEN_RE_PATTERN = r"[ঀ-৿]+|[A-Za-z]+|\d+|[^\sA-Za-z\dঀ-৿]"
TOKEN_RE = re.compile(TOKEN_RE_PATTERN)
SENT_SPLIT_RE = re.compile(r"(?<=[।.!?])\s+")
BN_RE = re.compile(r"[ঀ-৿]")
WORD_RE = re.compile(r"[ঀ-৿A-Za-z\d]")


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(norm(text))


def word_tokens(tokens: Iterable[str]) -> list[str]:
    return [t.lower() for t in tokens if WORD_RE.match(t)]


def shingles(words: list[str], k: int = 5) -> set[str]:
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def opaque_id(salt: str, raw: str, prefix: str = "S", n: int = 12) -> str:
    return prefix + hashlib.sha256((salt + "|" + raw).encode("utf-8")).hexdigest()[:n]


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_conll(path: str | Path, rows: list[dict]) -> None:
    """CoNLL-style TSV: ``# sent_id = ID`` then ``token<TAB>tag`` lines; blank line between sentences."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(f"# sent_id = {r['sentence_id']}\n")
            for tok, tag in zip(r["tokens"], r.get("tags") or [""] * len(r["tokens"])):
                fh.write(f"{tok}\t{tag or ''}\n")
            fh.write("\n")


def read_conll(path: str | Path) -> list[dict]:
    rows, cur = [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# sent_id ="):
            cur = {"sentence_id": line.split("=", 1)[1].strip(), "tokens": [], "tags": []}
            rows.append(cur)
        elif not line.strip():
            cur = None
        elif cur is not None:
            tok, _, tag = line.partition("\t")
            cur["tokens"].append(tok)
            cur["tags"].append(tag.strip())
    return rows


def bio_errors(tags: list[str]) -> list[str]:
    """Strict BIO well-formedness: tags in schema; ``I-X`` must follow ``B-X`` or ``I-X``."""
    errs, prev = [], "O"
    for i, t in enumerate(tags):
        if t not in LABEL_SET:
            errs.append(f"token {i}: unknown tag {t!r}")
        elif t.startswith("I-") and prev[2:] != t[2:]:
            errs.append(f"token {i}: {t} does not continue a {t[2:]} span (prev {prev})")
        prev = t if t in LABEL_SET else "O"
    return errs
