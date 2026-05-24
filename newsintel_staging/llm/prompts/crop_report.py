"""Pass-2 prompt for the ``crop_report`` event type."""

from __future__ import annotations

from typing import Any

from ._pass2_common import COMMON_RULES, render_article

SYSTEM_PROMPT: str = f"""You are a strict JSON extractor for AGRICULTURAL CROP PRODUCTION REPORTS.

An article has been pre-classified as describing one or more crop production reports.
Extract one CropReport per (crop_name, location, season, year) tuple stated in the article.

Per-event fields:
- crop_name: e.g., "Aman paddy", "Boro paddy", "wheat", "jute", "potato".
- area_hectares: numeric, in hectares. null if not stated in hectares.
  Convert from "lakh acres" or similar ONLY if the conversion is in the article.
- yield_value + yield_unit: numeric output + verbatim unit ("tonnes per hectare",
  "lakh tonnes", "metric tons", "bushels"). null if not stated.
- season: verbatim season name (e.g., "Aman", "Boro", "Rabi", "Kharif"), or null.
- production_year: integer year if stated, else null.
- location_text: district / region / country, or null.
- event_date_text: typically the reporting date or season window, or null.

DO NOT extract:
- Crop price discussions or market trends.
- General agricultural policy commentary.
- International trade decisions (those are not production reports).

{COMMON_RULES}"""


def build_messages(
    *,
    article_id: str,
    title: str,
    body: str,
    source: str = "",
    published_at: str | None = None,
    regex_hints: dict | None = None,
) -> list[dict[str, Any]]:
    user = render_article(
        article_id=article_id,
        title=title,
        body=body,
        source=source,
        published_at=published_at,
    )
    user += f"\nReturn one CropReportPass2Output JSON object. Use article_id: {article_id}."

    # Optionally append regex-extracted count hints. The LLM is told to verify them.
    if regex_hints:
        from ._pass2_common import format_hint_block
        block = format_hint_block(regex_hints)
        if block:
            user = user + "\n\n" + block

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
