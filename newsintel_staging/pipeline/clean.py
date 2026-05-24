"""Stage 02 -- clean + deduplicate canonical articles.

Pipeline operations, in order, on the canonical DataFrame produced by
:mod:`newsintel_staging.pipeline.ingest`:

1. NFC-normalize Unicode in ``title`` and ``body``.
2. Strip C0/C1 control characters (keeping ``\\n``, ``\\r``, ``\\t``).
3. Normalize line endings to ``\\n``; collapse horizontal whitespace; collapse
   runs of >=3 newlines to a single paragraph break.
4. Trim whitespace per line and overall.
5. Recompute ``body_hash`` (MD5 of the cleaned body) and ``word_count``.
6. Drop rows whose cleaned body is empty.
7. Drop rows whose cleaned body is shorter than ``min_body_words`` words
   (default 50; configurable per call).
8. Deduplicate by ``body_hash`` (keeps the first occurrence -- deterministic).

Returns a ``(cleaned_df, DedupReport)`` tuple. The report is a small
dataclass the notebook serializes to JSON.

This stage is the *only* place that removes rows; notebook 01 preserves
counts and notebook 03+ only annotates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: Default minimum body length in whitespace-split tokens. Articles below
#: this threshold are dropped by :func:`clean_articles`.
MIN_BODY_WORDS: int = 50

#: C0 + C1 control characters EXCEPT the three whitespace characters that
#: pandas/parquet handle cleanly (``\t``, ``\n``, ``\r``).
#:   - \x00-\x08  C0 control (NUL, SOH, STX, ETX, EOT, ENQ, ACK, BEL, BS)
#:   - \x0b-\x0c  VT, FF
#:   - \x0e-\x1f  SO, SI, DLE, DC1-4, NAK, SYN, ETB, CAN, EM, SUB, ESC, FS-US
#:   - \x7f       DEL
#:   - \x80-\x9f  C1 control set
_CONTROL_CHARS_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
_MULTI_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINES_RE = re.compile(r"\n{3,}")


# --------------------------------------------------------------------------- #
# Report dataclass
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DedupReport:
    """Summary of what ``clean_articles`` did to its input."""

    input_rows: int
    dropped_empty_body: int
    dropped_short_body: int
    dropped_duplicate_body_hash: int
    output_rows: int
    min_body_words: int

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #


def clean_text(text: str | None) -> str:
    """NFC-normalize, strip control chars, collapse whitespace.

    Paragraph structure (blank-line-separated paragraphs) is preserved -- the
    Pass-2 LLM prompts rely on it. Runs of >=3 newlines collapse to exactly
    two (``\\n\\n``).
    """
    if not text:
        return ""

    t = unicodedata.normalize("NFC", str(text))
    t = _CONTROL_CHARS_RE.sub("", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _MULTI_HORIZONTAL_WS_RE.sub(" ", t)
    t = _MULTI_NEWLINES_RE.sub("\n\n", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return t.strip()


# --------------------------------------------------------------------------- #
# Main pipeline function
# --------------------------------------------------------------------------- #


def clean_articles(
    df: pd.DataFrame,
    *,
    min_body_words: int = MIN_BODY_WORDS,
) -> tuple[pd.DataFrame, DedupReport]:
    """Clean and dedup a canonical-article DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of :func:`newsintel_staging.pipeline.ingest.canonical_to_dataframe`.
        Must contain at least ``title``, ``body``, ``body_hash``, ``word_count``
        columns.
    min_body_words : int, default :data:`MIN_BODY_WORDS`
        Lower bound (inclusive) for the cleaned body's word count.

    Returns
    -------
    (cleaned_df, report)
        - ``cleaned_df`` has the same schema as ``df`` plus updated
          ``body``, ``title``, ``body_hash``, and ``word_count`` columns,
          with a reset integer index.
        - ``report`` is a :class:`DedupReport` with input/output counts and
          per-reason drop counts.
    """
    input_rows = len(df)
    if input_rows == 0:
        return df.copy().reset_index(drop=True), DedupReport(
            input_rows=0,
            dropped_empty_body=0,
            dropped_short_body=0,
            dropped_duplicate_body_hash=0,
            output_rows=0,
            min_body_words=min_body_words,
        )

    out = df.copy()

    # 1-4: clean text in title + body.
    out["title"] = out["title"].astype("string").fillna("").map(clean_text)
    out["body"] = out["body"].astype("string").fillna("").map(clean_text)

    # 5: recompute body_hash + word_count from cleaned body.
    out["body_hash"] = out["body"].map(_md5_text)
    out["word_count"] = out["body"].map(_word_count)

    # 6: drop empty bodies.
    before = len(out)
    out = out[out["body"].str.len() > 0]
    dropped_empty = before - len(out)

    # 7: drop short bodies.
    before = len(out)
    out = out[out["word_count"] >= min_body_words]
    dropped_short = before - len(out)

    # 8: dedup by body_hash (keep first).
    before = len(out)
    out = out.drop_duplicates(subset=["body_hash"], keep="first")
    dropped_dupe = before - len(out)

    out = out.reset_index(drop=True)

    report = DedupReport(
        input_rows=input_rows,
        dropped_empty_body=dropped_empty,
        dropped_short_body=dropped_short,
        dropped_duplicate_body_hash=dropped_dupe,
        output_rows=len(out),
        min_body_words=min_body_words,
    )
    logger.info(
        "clean_articles: %d in -> %d out  (empty=%d short=%d dupe=%d)",
        input_rows, len(out), dropped_empty, dropped_short, dropped_dupe,
    )
    return out, report


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #


def write_cleaned_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    """Write the cleaned DataFrame to parquet (overwrites)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d rows to %s", len(df), out_path)
    return out_path


def write_dedup_report(report: DedupReport, out_path: Path) -> Path:
    """Serialize the :class:`DedupReport` to JSON (overwrites)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    logger.info("Wrote dedup report to %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Private helpers
# --------------------------------------------------------------------------- #


def _md5_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def _word_count(text: str) -> int:
    return len(text.split()) if text else 0
