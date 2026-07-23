from datetime import date, datetime, timedelta
from typing import Any

from app.services.bengali.text_utils import contains_bengali


def resolve_bengali_relative_date(text: str | None, published_at: Any) -> str | None:
    base_date = _to_date(published_at)
    if not text or base_date is None or not contains_bengali(text):
        return None

    if "পরশু" in text:
        return (base_date - timedelta(days=2)).isoformat()
    if "গতকাল" in text:
        return (base_date - timedelta(days=1)).isoformat()
    if "আজ" in text:
        return base_date.isoformat()
    return None


def _to_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        if cleaned.endswith("Z"):
            cleaned = cleaned.replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(cleaned).date()
        except ValueError:
            try:
                return date.fromisoformat(cleaned[:10])
            except ValueError:
                return None
    return None
