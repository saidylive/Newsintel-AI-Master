"""Stage 01 — ingest + normalize the Kaggle CSV into CanonicalArticle parquet.

Pure Python; no Jupyter imports, no path constants. The notebook
(``notebooks/staging/01_ingest_normalize.ipynb``) is the thin driver that
chooses paths and calls the four functions below.

Raw Kaggle schema (input)
-------------------------

The Kaggle dataset ``sanjidh090/resultpf`` ships as a single CSV,
``bd_eng_news_daily.csv``, with these columns:

============================ =================================================
Column                       Description
============================ =================================================
``Unnamed: 0``               Original row index from the upstream scrape.
``title``                    Article headline.
``text``                     Article body.
``publish_date``             Reported publish timestamp (mixed string formats).
``urls``                     Source URL (always populated).
``news_collection_time``     Scrape timestamp.
``publisher``                Publisher slug; ~11.5% null.
============================ =================================================

Canonical schema (output)
-------------------------

Every row is normalized into a :class:`~newsintel_staging.schemas.article.CanonicalArticle`
and written as parquet via pyarrow. See that model for the field list.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from newsintel_staging.schemas.article import CanonicalArticle

logger = logging.getLogger(__name__)


RAW_KAGGLE_COLUMNS: tuple[str, ...] = (
    "Unnamed: 0",
    "title",
    "text",
    "publish_date",
    "urls",
    "news_collection_time",
    "publisher",
)

DEFAULT_PUBLISHER: str = "unknown"


# --------------------------------------------------------------------------- #
# Public functions
# --------------------------------------------------------------------------- #


def load_kaggle_csv(csv_path: Path) -> pd.DataFrame:
    """Read the raw Kaggle CSV into a DataFrame.

    Parameters
    ----------
    csv_path : Path
        Path to ``bd_eng_news_daily.csv`` (produced by notebook 00).

    Returns
    -------
    pandas.DataFrame
        Raw rows. Validates that the expected columns are present.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Kaggle CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    missing = [c for c in RAW_KAGGLE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Kaggle CSV {csv_path.name} missing expected columns: {missing}. "
            f"Got columns: {list(df.columns)}"
        )
    logger.info("Loaded %d rows from %s", len(df), csv_path)
    return df


def normalize_to_canonical(df_raw: pd.DataFrame) -> list[CanonicalArticle]:
    """Convert raw Kaggle rows into validated ``CanonicalArticle`` models.

    - Column renames: ``text→body``, ``urls→url``, ``publisher→source``,
      ``publish_date→published_at``, ``news_collection_time→collected_at``.
    - ``publisher`` null → ``"unknown"`` (per design Q11).
    - ``body_hash`` is MD5(body) — used by notebook 02 for dedup.
    - ``article_id`` is ``"kaggle__" + md5(url)[:16]`` for stable, traceable
      cross-run identity.
    - Timestamps parsed with ``pandas.to_datetime(errors="coerce")``,
      yielding ``None`` for unparseable values (downstream stages decide
      whether to drop those).

    Raises
    ------
    pydantic.ValidationError
        If any row fails the ``CanonicalArticle`` contract. Notebook 01
        catches and reports.
    """
    records: list[CanonicalArticle] = []

    for raw in df_raw.itertuples(index=False):
        title = _safe_str(getattr(raw, "title", ""))
        body = _safe_str(getattr(raw, "text", ""))
        url = _safe_str(getattr(raw, "urls", ""))
        publisher_raw = getattr(raw, "publisher", None)
        source = (
            _safe_str(publisher_raw)
            if publisher_raw is not None and not _is_nan(publisher_raw) and str(publisher_raw).strip()
            else DEFAULT_PUBLISHER
        )

        article = CanonicalArticle(
            article_id=_make_article_id(url, title=title, source=source),
            title=title,
            body=body,
            url=url,
            source=source,
            published_at=_parse_datetime(getattr(raw, "publish_date", None)),
            collected_at=_parse_datetime(getattr(raw, "news_collection_time", None)),
            language="en",
            body_hash=_md5(body),
            word_count=_word_count(body),
        )
        records.append(article)

    return records


def canonical_to_dataframe(records: list[CanonicalArticle]) -> pd.DataFrame:
    """Serialize a list of validated models into a DataFrame ready for parquet.

    Each model is dumped via ``model_dump(mode="json")`` so timestamps
    become ISO strings — but we then re-cast ``published_at`` /
    ``collected_at`` back to pandas datetimes (UTC) for efficient parquet
    columns.
    """
    if not records:
        # Stable, empty DataFrame with the right columns.
        empty_cols = list(CanonicalArticle.model_fields.keys())
        return pd.DataFrame(columns=empty_cols)

    rows = [r.model_dump(mode="json") for r in records]
    df = pd.DataFrame(rows)
    for col in ("published_at", "collected_at"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def write_canonical_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    """Write the canonical DataFrame to parquet (overwrites)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d rows to %s", len(df), out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _safe_str(value: object) -> str:
    """Coerce any value (incl. NaN) to a stripped string. NaN → ''."""
    if value is None or _is_nan(value):
        return ""
    return str(value).strip()


def _is_nan(value: object) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_datetime(value: object) -> pd.Timestamp | None:
    """Parse mixed datetime strings to tz-aware UTC pandas.Timestamp.

    Returns ``None`` for unparseable / missing values.
    """
    if value is None or _is_nan(value) or str(value).strip() == "":
        return None
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def _make_article_id(url: str, *, title: str = "", source: str = "") -> str:
    """Deterministic article id. Prefers MD5(url); falls back to MD5(title|source)."""
    seed = url.strip() or f"{title}|{source}".strip("|")
    if not seed:
        raise ValueError("Cannot build article_id: url, title, and source are all empty.")
    return f"kaggle__{hashlib.md5(seed.encode('utf-8', errors='ignore')).hexdigest()[:16]}"


def _word_count(text: str) -> int:
    return len(text.split()) if text else 0
