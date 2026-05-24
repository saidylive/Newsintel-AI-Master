"""Stage 04 — review Pass-1 results and filter to target-event articles.

No LLM calls. Pure pandas. The notebook (``04_pass1_review.ipynb``) is the
thin driver that loads ``03_pass1_results.parquet``, calls
:func:`filter_pass1_to_targets`, and writes ``04_pass1_filtered.parquet``.

What "filter to targets" means
------------------------------

Pass-1 emits one row per article. Some articles have ``no_event=True``
(none of the four target types apply). This stage drops those, keeping
only rows with at least one Pass-1 event. The output is the input for
notebooks 05/06/07/07b (Pass-2).

Schema of the filtered parquet is identical to the input — same columns
(``article_id``, ``no_event``, ``events``, ``event_types``, four
``has_*`` booleans, ``top_confidence``). Only the row set shrinks.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


# Keep in sync with newsintel_staging.schemas.pass1.Pass1EventType.
TARGET_TYPES: tuple[str, ...] = ("accident", "disaster", "crop_report", "crime")


@dataclass(slots=True, frozen=True)
class Pass1FilterReport:
    """Summary counts emitted alongside the filtered parquet."""

    input_rows: int
    rows_dropped_no_event: int
    rows_kept_target_event: int
    per_type_counts: dict[str, int] = field(default_factory=dict)
    per_type_only_counts: dict[str, int] = field(default_factory=dict)
    multi_type_count: int = 0

    def to_jsonable(self) -> dict:
        return asdict(self)

    def assert_balanced(self) -> None:
        if self.input_rows != self.rows_dropped_no_event + self.rows_kept_target_event:
            raise AssertionError(
                f"Pass1FilterReport unbalanced: input={self.input_rows}, "
                f"dropped={self.rows_dropped_no_event}, kept={self.rows_kept_target_event}"
            )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def filter_pass1_to_targets(
    pass1_df: pd.DataFrame,
) -> tuple[pd.DataFrame, Pass1FilterReport]:
    """Drop ``no_event=True`` rows; report per-type counts.

    Parameters
    ----------
    pass1_df:
        Output of notebook 03 (``03_pass1_results.parquet``). Must contain
        ``no_event`` and the four ``has_<type>`` columns.

    Returns
    -------
    (filtered_df, report)
    """
    required = {"no_event", *(f"has_{t}" for t in TARGET_TYPES)}
    missing = required - set(pass1_df.columns)
    if missing:
        raise ValueError(
            f"pass1_df missing required columns: {sorted(missing)}. "
            f"Got: {sorted(pass1_df.columns)}"
        )

    input_rows = len(pass1_df)
    if input_rows == 0:
        empty_report = Pass1FilterReport(
            input_rows=0,
            rows_dropped_no_event=0,
            rows_kept_target_event=0,
            per_type_counts={t: 0 for t in TARGET_TYPES},
            per_type_only_counts={t: 0 for t in TARGET_TYPES},
            multi_type_count=0,
        )
        return pass1_df.copy().reset_index(drop=True), empty_report

    # Keep rows that have at least one target event.
    keep_mask = ~pass1_df["no_event"].astype(bool)
    filtered = pass1_df.loc[keep_mask].reset_index(drop=True)

    # Per-type counts (a row can contribute to multiple — counts may overlap).
    per_type = {t: int(filtered[f"has_{t}"].sum()) for t in TARGET_TYPES}

    # Count articles that have ONLY one specific type vs multiple types.
    type_count_per_row = filtered[[f"has_{t}" for t in TARGET_TYPES]].sum(axis=1)
    per_type_only: dict[str, int] = {}
    for t in TARGET_TYPES:
        only_this = (filtered[f"has_{t}"]) & (type_count_per_row == 1)
        per_type_only[t] = int(only_this.sum())
    multi_type_count = int((type_count_per_row > 1).sum())

    report = Pass1FilterReport(
        input_rows=input_rows,
        rows_dropped_no_event=input_rows - len(filtered),
        rows_kept_target_event=len(filtered),
        per_type_counts=per_type,
        per_type_only_counts=per_type_only,
        multi_type_count=multi_type_count,
    )
    report.assert_balanced()
    logger.info(
        "filter_pass1: %d in → %d kept (%d no_event dropped); "
        "per-type counts %s; multi-type rows %d",
        input_rows, len(filtered), report.rows_dropped_no_event,
        per_type, multi_type_count,
    )
    return filtered, report


def write_pass1_filtered_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    """Write the filtered DataFrame (overwrites)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d filtered Pass-1 rows to %s", len(df), out_path)
    return out_path
