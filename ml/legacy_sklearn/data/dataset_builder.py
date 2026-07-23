"""
Build ML-ready labeled datasets from staging pipeline parquets.

Sources
-------
Binary labels  : data/staging/03_pass1_results.parquet  (no_event column)
Event-type labels: data/staging/05-07b pass2 parquets   (one per type)
Article text   : data/staging/02_cleaned_articles.parquet
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DatasetStats:
    total: int
    positive: int
    negative: int
    label_distribution: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [f"Total: {self.total:,}  |  Pos: {self.positive:,}  |  Neg: {self.negative:,}"]
        for k, v in sorted(self.label_distribution.items()):
            pct = 100 * v / self.total if self.total else 0
            lines.append(f"  {k}: {v:,} ({pct:.1f}%)")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Builder
# ──────────────────────────────────────────────────────────────────────────────

class DatasetBuilder:
    """
    Build ML-ready labeled datasets from staging pipeline parquets.

    Parameters
    ----------
    articles_path      : Path to 02_cleaned_articles.parquet
    pass1_path         : Path to 03_pass1_results.parquet
    pass2_*_path       : Optional paths to Pass-2 parquets per event type
    """

    EVENT_TYPES = ("accident", "disaster", "crop_report", "crime")

    def __init__(
        self,
        articles_path: Path | str,
        pass1_path: Path | str,
        pass2_accident_path: Optional[Path | str] = None,
        pass2_disaster_path: Optional[Path | str] = None,
        pass2_crop_path: Optional[Path | str] = None,
        pass2_crime_path: Optional[Path | str] = None,
    ) -> None:
        self.articles_path = Path(articles_path)
        self.pass1_path    = Path(pass1_path)
        self.pass2_paths: dict[str, Path] = {}
        if pass2_accident_path:
            self.pass2_paths["accident"]    = Path(pass2_accident_path)
        if pass2_disaster_path:
            self.pass2_paths["disaster"]    = Path(pass2_disaster_path)
        if pass2_crop_path:
            self.pass2_paths["crop_report"] = Path(pass2_crop_path)
        if pass2_crime_path:
            self.pass2_paths["crime"]       = Path(pass2_crime_path)

    # ── internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _first_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
        return next((c for c in candidates if c in df.columns), None)

    def _load_articles(self) -> pd.DataFrame:
        """Load article text → {article_id, text, source?, language?}."""
        df = pd.read_parquet(self.articles_path)

        id_col = self._first_col(df, ["article_id", "external_id", "id"]) or df.columns[0]
        if id_col != "article_id":
            df = df.rename(columns={id_col: "article_id"})

        title = df.get("title", pd.Series("", index=df.index)).fillna("").astype(str)
        body  = df.get("body",  pd.Series("", index=df.index)).fillna("").astype(str)
        # Combine title + body so the classifier sees both signals.
        # A short separator avoids title/body n-gram bleed.
        df["text"] = (title + " . " + body).str.strip()

        cols = ["article_id", "text"]
        for extra in ("source", "language", "published_at"):
            if extra in df.columns:
                cols.append(extra)

        result = df[cols].drop_duplicates("article_id").reset_index(drop=True)
        logger.debug("Loaded %d articles from %s", len(result), self.articles_path)
        return result

    # ── public API ────────────────────────────────────────────────────────────

    def build_binary_dataset(self) -> tuple[pd.DataFrame, DatasetStats]:
        """
        Build binary relevance dataset (event / no_event).

        Returns
        -------
        df     : article_id | text | label (0=no_event, 1=event) | source?
        stats  : DatasetStats
        """
        if not self.articles_path.exists():
            raise FileNotFoundError(f"Articles parquet not found: {self.articles_path}")
        if not self.pass1_path.exists():
            raise FileNotFoundError(f"Pass-1 parquet not found: {self.pass1_path}")

        articles = self._load_articles()

        p1 = pd.read_parquet(self.pass1_path)
        id_col = self._first_col(p1, ["article_id", "external_id", "id"]) or p1.columns[0]
        if id_col != "article_id":
            p1 = p1.rename(columns={id_col: "article_id"})

        # Discover the label column — different notebook runs may name it differently
        no_event_col = self._first_col(p1, ["no_event", "is_no_event", "no_event_flag"])
        if no_event_col is None:
            raise ValueError(
                f"Cannot find no_event column in {self.pass1_path}. "
                f"Available columns: {list(p1.columns)}"
            )

        p1 = p1.rename(columns={no_event_col: "_no_event"})
        p1["label"] = (~p1["_no_event"].astype(bool)).astype(int)

        merged = articles.merge(
            p1[["article_id", "label"]].drop_duplicates("article_id"),
            on="article_id",
            how="inner",
        )
        merged = merged.dropna(subset=["text", "label"])
        merged["text"] = merged["text"].astype(str)

        keep_cols = ["article_id", "text", "label"]
        if "source" in merged.columns:
            keep_cols.append("source")

        merged = merged[keep_cols].reset_index(drop=True)

        n_pos = int((merged["label"] == 1).sum())
        n_neg = int((merged["label"] == 0).sum())
        stats = DatasetStats(
            total=len(merged),
            positive=n_pos,
            negative=n_neg,
            label_distribution={"event": n_pos, "no_event": n_neg},
        )
        logger.info("Binary dataset built.\n%s", stats)
        return merged, stats

    def build_event_type_dataset(self) -> tuple[pd.DataFrame, DatasetStats]:
        """
        Build multiclass event-type dataset from Pass-2 parquets.

        Returns
        -------
        df     : article_id | text | event_type | source?
        stats  : DatasetStats
        """
        if not self.pass2_paths:
            raise ValueError("No Pass-2 parquet paths configured.")

        articles = self._load_articles()
        type_frames: list[pd.DataFrame] = []

        for event_type, path in self.pass2_paths.items():
            if not path.exists():
                logger.warning("Pass-2 file missing, skipping: %s", path)
                continue

            df = pd.read_parquet(path)
            id_col = self._first_col(df, ["article_id", "external_id", "id"]) or df.columns[0]
            if id_col != "article_id":
                df = df.rename(columns={id_col: "article_id"})

            df["event_type"] = event_type
            type_frames.append(
                df[["article_id", "event_type"]].drop_duplicates("article_id")
            )
            logger.debug("  %s: %d rows from %s", event_type, len(df), path.name)

        if not type_frames:
            raise ValueError("No Pass-2 data loaded — check that parquet files exist.")

        all_events = (
            pd.concat(type_frames, ignore_index=True)
            .drop_duplicates("article_id")
        )

        merged = articles.merge(all_events, on="article_id", how="inner")
        merged = merged.dropna(subset=["text", "event_type"])
        merged["text"] = merged["text"].astype(str)

        keep_cols = ["article_id", "text", "event_type"]
        if "source" in merged.columns:
            keep_cols.append("source")

        merged = merged[keep_cols].reset_index(drop=True)
        dist = {str(k): int(v) for k, v in merged["event_type"].value_counts().items()}

        stats = DatasetStats(
            total=len(merged),
            positive=len(merged),
            negative=0,
            label_distribution=dist,
        )
        logger.info("Event-type dataset built.\n%s", stats)
        return merged, stats
