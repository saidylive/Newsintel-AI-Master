"""Stage 10 — normalize numeric fields and locate them in the article body.

No LLM. For every Pass-2 event, walk its numeric fields and produce a
list of :class:`NumericValue` records. Two flavors:

1. **Already-typed counts** (``death_count: 3``, ``area_hectares: 1.36``)
   — wrap as ``NumericValue`` and try to locate the digit form in the
   article body to produce a span. Adds a ``located`` boolean.
2. **Free-text amounts** (``damage_amount_text: "Tk 50 crore"``) — parse
   the string with a small Bangladesh-flavored parser (lakh/crore/etc.),
   normalize to the canonical currency unit (BDT/USD/…), and attach the
   located span when found.

The notebook is the thin driver. Output parquet adds two columns to the
notebook-09 events: ``numeric_values`` (list[dict]) and
``numeric_values_located_count`` (int).
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from newsintel_staging.schemas.base import NumericValue, SourceSpan

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Per-event-type numeric field schema
# --------------------------------------------------------------------------- #


# field_name → canonical unit. Fields not listed get unit=None.
COUNT_FIELD_UNITS: dict[str, dict[str, str]] = {
    "accident":    {"death_count": "people", "injury_count": "people", "missing_count": "people"},
    "disaster":    {
        "affected_count":  "people",
        "death_count":     "people",
        "injury_count":    "people",
        "displaced_count": "people",
    },
    "crime":       {"victim_count": "people", "suspect_count": "people", "arrested_count": "people"},
    "crop_report": {
        "area_hectares":   "hectares",
        "yield_value":     "yield_units",   # actual unit comes from yield_unit field
        "production_year": "year",
    },
}

#: Fields that are FREE TEXT amounts (need parsing).
AMOUNT_TEXT_FIELDS: dict[str, dict[str, str]] = {
    "disaster":    {"damage_amount_text": "currency"},
}


# --------------------------------------------------------------------------- #
# Multipliers — Indian-subcontinent + western
# --------------------------------------------------------------------------- #

_MULTIPLIERS: dict[str, float] = {
    "thousand":  1_000,
    "k":         1_000,
    "million":   1_000_000,
    "m":         1_000_000,
    "mn":        1_000_000,
    "billion":   1_000_000_000,
    "bn":        1_000_000_000,
    "trillion":  1_000_000_000_000,
    "lakh":      100_000,
    "lac":       100_000,
    "lacs":      100_000,
    "lakhs":     100_000,
    "crore":     10_000_000,
    "crores":    10_000_000,
    "kanal":     1,  # rare; placeholder
}

_CURRENCY_MARKERS: dict[str, str] = {
    "tk":   "BDT",
    "৳":    "BDT",
    "bdt":  "BDT",
    "taka": "BDT",
    "$":    "USD",
    "usd":  "USD",
    "us$":  "USD",
    "₹":    "INR",
    "rs":   "INR",
    "rs.":  "INR",
    "inr":  "INR",
    "€":    "EUR",
    "eur":  "EUR",
    "£":    "GBP",
    "gbp":  "GBP",
}

# Matches: optional currency prefix, a decimal number (with commas),
# optional whitespace, optional multiplier word, optional currency suffix.
#
# Number form: comma-grouped (requires AT LEAST ONE comma — "1,000") OR plain
# (any-length digit run). Bare commas-with-zero-groups isn't possible.
_AMOUNT_RE = re.compile(
    r"""
    (?P<prefix>[৳$£€]|[Tt][Kk]|US\$|BDT|USD|INR|EUR|GBP|Rs\.?)?
    \s*
    (?P<number>\d{1,3}(?:[,]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    \s*
    (?P<mult>lakhs?|lacs?|crores?|thousand|million|billion|trillion|mn|bn|m|k)?
    \s*
    (?P<suffix>taka|crore|lakh|million|billion|USD|BDT|INR|EUR|GBP|US\$|৳|\$|£|€)?
    """,
    re.IGNORECASE | re.VERBOSE,
)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class NumberNormalizationReport:
    input_events: int
    input_numeric_field_slots: int
    emitted_numeric_values: int
    located_in_body: int
    not_located: int
    free_text_amounts_parsed: int
    free_text_amounts_failed: int
    per_field_emitted: dict[str, int] = field(default_factory=dict)

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


def parse_amount_text(text: str) -> tuple[float, str | None] | None:
    """Parse "Tk 50 crore" / "USD 2 million" / "1.5 lakh" → ``(value, currency)``.

    Returns ``None`` if no number is found.
    """
    if not text:
        return None
    m = _AMOUNT_RE.search(text)
    if not m:
        return None
    number_str = m.group("number").replace(",", "")
    try:
        base = float(number_str)
    except ValueError:
        return None

    multiplier = 1.0
    mult_tok = (m.group("mult") or m.group("suffix") or "").lower()
    if mult_tok in _MULTIPLIERS:
        multiplier = _MULTIPLIERS[mult_tok]

    # Currency: prefix wins, then suffix.
    currency: str | None = None
    for tok in (m.group("prefix"), m.group("suffix")):
        if not tok:
            continue
        key = tok.lower().strip(".")
        if key in _CURRENCY_MARKERS:
            currency = _CURRENCY_MARKERS[key]
            break

    return base * multiplier, currency


def locate_number_in_text(value: float, body: str) -> SourceSpan | None:
    """Find ``value`` as a digit string in ``body``. Returns the first
    matching span or ``None``.

    Handles:
    - Integers: ``3`` → searches for ``"3"`` as a standalone word
    - Floats:   ``1.36`` → searches for ``"1.36"``
    - Comma-thousands: ``1000`` → also tries ``"1,000"`` / ``"1 000"``
    - Years:    ``2024`` → just the literal digit string

    Whole-word check (``\\b``) avoids matching ``"3"`` inside ``"30"`` or ``"123"``.
    """
    if value is None or body is None or body == "":
        return None
    candidates = _digit_string_candidates(value)
    for s in candidates:
        # \b doesn't work cleanly around commas/dots — fall back to a
        # manually-bounded regex.
        pattern = r"(?<![\d.,])" + re.escape(s) + r"(?![\d.,])"
        m = re.search(pattern, body)
        if m:
            return SourceSpan(
                field="body",
                start=m.start(),
                end=m.end(),
                text=m.group(0),
            )
    return None


def normalize_event_numbers(
    event: dict[str, Any],
    event_type: str,
    body: str,
) -> list[NumericValue]:
    """Walk an event dict, emit a NumericValue per populated numeric field."""
    out: list[NumericValue] = []

    # 1. Count / amount fields
    count_specs = COUNT_FIELD_UNITS.get(event_type, {})
    for field_name, unit_hint in count_specs.items():
        raw = event.get(field_name)
        if raw is None:
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        # For yield_value, prefer the event's yield_unit when set.
        unit = unit_hint
        if field_name == "yield_value" and event.get("yield_unit"):
            unit = str(event["yield_unit"])
        span = locate_number_in_text(v, body)
        out.append(NumericValue(
            field_name=field_name,
            raw_text=_format_raw(raw),
            value=v,
            unit=unit,
            span=span,
            located=span is not None,
        ))

    # 2. Free-text amounts
    amount_specs = AMOUNT_TEXT_FIELDS.get(event_type, {})
    for field_name, _ in amount_specs.items():
        raw_text = event.get(field_name)
        if not raw_text:
            continue
        parsed = parse_amount_text(str(raw_text))
        if parsed is None:
            # Emit a NumericValue with value=0 + located=False so it's visible
            # in the report as "failed to parse".
            out.append(NumericValue(
                field_name=field_name,
                raw_text=str(raw_text),
                value=0.0,
                unit=event.get(_companion_field(event_type, field_name)),
                span=None,
                located=False,
                confidence=0.0,
            ))
            continue
        value, currency = parsed
        unit = currency or event.get(_companion_field(event_type, field_name))
        # Locate the ORIGINAL digit string (e.g. "50") from raw_text, not
        # the multiplier-expanded value (500_000_000) — the latter rarely
        # appears literally in the article body.
        span = _locate_amount_in_body(str(raw_text), body)
        out.append(NumericValue(
            field_name=field_name,
            raw_text=str(raw_text),
            value=value,
            unit=unit,
            span=span,
            located=span is not None,
        ))

    return out


def normalize_events_for_batch(
    events_df: pd.DataFrame,
    articles_df: pd.DataFrame,
) -> tuple[pd.DataFrame, NumberNormalizationReport]:
    """Apply :func:`normalize_event_numbers` across every event row."""
    required = {"article_id", "event_index", "event_type", "event"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(
            f"events_df missing required columns: {sorted(missing)}; "
            f"got {sorted(events_df.columns)}"
        )

    body_by_aid = articles_df.set_index("article_id")["body"]

    rows: list[dict[str, Any]] = []
    emitted = 0
    located = 0
    not_located = 0
    field_slots = 0
    parsed_amounts = 0
    failed_amounts = 0
    per_field: dict[str, int] = {}

    for src_row in events_df.itertuples(index=False):
        ev = dict(src_row.event)
        body = body_by_aid.get(src_row.article_id) or ""

        # Count "field slots" = numeric fields that ARE populated.
        for fn in COUNT_FIELD_UNITS.get(src_row.event_type, {}):
            if ev.get(fn) is not None:
                field_slots += 1
        for fn in AMOUNT_TEXT_FIELDS.get(src_row.event_type, {}):
            if ev.get(fn):
                field_slots += 1

        nvs = normalize_event_numbers(ev, src_row.event_type, body)
        emitted += len(nvs)
        for nv in nvs:
            per_field[nv.field_name] = per_field.get(nv.field_name, 0) + 1
            if nv.located:
                located += 1
            else:
                not_located += 1
            if nv.field_name in AMOUNT_TEXT_FIELDS.get(src_row.event_type, {}):
                if nv.value > 0:
                    parsed_amounts += 1
                else:
                    failed_amounts += 1

        out_row = {k: getattr(src_row, k) for k in events_df.columns}
        out_row["numeric_values"] = [nv.model_dump(mode="json") for nv in nvs]
        out_row["numeric_values_located_count"] = sum(1 for nv in nvs if nv.located)
        rows.append(out_row)

    out_df = pd.DataFrame(rows)
    report = NumberNormalizationReport(
        input_events=len(events_df),
        input_numeric_field_slots=field_slots,
        emitted_numeric_values=emitted,
        located_in_body=located,
        not_located=not_located,
        free_text_amounts_parsed=parsed_amounts,
        free_text_amounts_failed=failed_amounts,
        per_field_emitted=per_field,
    )
    logger.info(
        "normalize_numbers: %d events, %d field slots → %d NumericValues "
        "(%d located, %d not located); %d amounts parsed, %d failed",
        len(events_df), field_slots, emitted, located, not_located,
        parsed_amounts, failed_amounts,
    )
    return out_df, report


def write_normalized_parquet(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info("Wrote %d normalized event rows to %s", len(df), out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _format_raw(value: Any) -> str:
    """Pretty-print a numeric for the ``raw_text`` field (no trailing .0)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f.is_integer():
        return str(int(f))
    return str(f)


def _digit_string_candidates(value: float) -> list[str]:
    """Return the digit strings to search for, longest-first."""
    out: list[str] = []
    if value == int(value):
        v = int(value)
        s = str(v)
        out.append(s)
        # Comma-separated form for thousands+ (e.g. 1,000 / 1,000,000)
        if v >= 1000:
            out.append(f"{v:,}")
            # Space-separated (e.g. some style guides)
            out.append(f"{v:,}".replace(",", " "))
    else:
        out.append(_format_raw(value))
    return out


def _locate_amount_in_body(raw_text: str, body: str) -> SourceSpan | None:
    """Extract the digit part from a free-text amount and locate it in body.

    e.g. ``raw_text="Tk 50 crore"`` → look for ``"50"`` in body.
    """
    m = _AMOUNT_RE.search(raw_text)
    if not m or not m.group("number"):
        return None
    digits = m.group("number").replace(",", "")
    try:
        value = float(digits)
    except ValueError:
        return None
    return locate_number_in_text(value, body)


def _companion_field(event_type: str, field_name: str) -> str | None:
    """Return the field whose value should populate ``unit`` when parsing
    a free-text amount. e.g. ``damage_amount_text`` → ``damage_currency``."""
    if field_name == "damage_amount_text":
        return "damage_currency"
    return None
