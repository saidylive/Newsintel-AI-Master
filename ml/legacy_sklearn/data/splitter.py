"""
Stratified train / val / test splitting with dataset versioning.

Splits are saved as parquets under data/datasets/<version>/ so training
runs are fully reproducible.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Version metadata
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SplitMeta:
    version: str
    created_at: str
    label_column: str
    n_train: int
    n_val: int
    n_test: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_seed: int
    label_distribution: dict[str, dict[str, int]]   # split → {label: count}
    output_dir: str

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))


# ──────────────────────────────────────────────────────────────────────────────
# Splitter
# ──────────────────────────────────────────────────────────────────────────────

class DatasetSplitter:
    """
    Stratified train/val/test splitter.

    Parameters
    ----------
    output_dir  : Root directory where versioned split folders are written.
    train_ratio : Fraction for training set (default 0.70).
    val_ratio   : Fraction for validation set (default 0.15).
    test_ratio  : Remainder goes to test (must sum to 1.0 with the others).
    random_seed : Reproducibility seed.
    """

    def __init__(
        self,
        output_dir: Path | str,
        train_ratio: float = 0.70,
        val_ratio: float   = 0.15,
        test_ratio: float  = 0.15,
        random_seed: int   = 42,
    ) -> None:
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        self.output_dir  = Path(output_dir)
        self.train_ratio = train_ratio
        self.val_ratio   = val_ratio
        self.test_ratio  = test_ratio
        self.random_seed = random_seed

    def split(
        self,
        df: pd.DataFrame,
        label_column: str,
        version: Optional[str] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitMeta]:
        """
        Split *df* into train / val / test and save versioned parquets.

        Returns
        -------
        train_df, val_df, test_df, SplitMeta
        """
        version = version or datetime.now(tz=timezone.utc).strftime("v%Y%m%d_%H%M%S")
        out_dir = self.output_dir / version
        out_dir.mkdir(parents=True, exist_ok=True)

        y = df[label_column].astype(str)

        # Step 1: peel off test set
        val_frac = self.val_ratio + self.test_ratio
        train_df, temp_df = train_test_split(
            df,
            test_size=val_frac,
            stratify=y,
            random_state=self.random_seed,
        )

        # Step 2: split temp into val / test
        y_temp    = temp_df[label_column].astype(str)
        test_frac = self.test_ratio / val_frac
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_frac,
            stratify=y_temp,
            random_state=self.random_seed,
        )

        # Persist
        train_df.to_parquet(out_dir / "train.parquet", index=False)
        val_df.to_parquet(out_dir   / "val.parquet",   index=False)
        test_df.to_parquet(out_dir  / "test.parquet",  index=False)

        def _dist(subset: pd.DataFrame) -> dict[str, int]:
            return {str(k): int(v) for k, v in subset[label_column].value_counts().items()}

        meta = SplitMeta(
            version=version,
            created_at=datetime.now(tz=timezone.utc).isoformat(),
            label_column=label_column,
            n_train=len(train_df),
            n_val=len(val_df),
            n_test=len(test_df),
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            random_seed=self.random_seed,
            label_distribution={
                "train": _dist(train_df),
                "val":   _dist(val_df),
                "test":  _dist(test_df),
            },
            output_dir=str(out_dir),
        )
        meta.save(out_dir / "meta.json")

        logger.info(
            "Split version %s → train=%d, val=%d, test=%d  saved to %s",
            version, len(train_df), len(val_df), len(test_df), out_dir,
        )
        return train_df, val_df, test_df, meta
