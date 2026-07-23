import re

from app.services.bengali.text_utils import clean_bengali_text


METRIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "death_count": (
        r"(?P<count>\d+)\s*(?:জন|জনের)?\s*(?:নিহত|মারা\s+গেছেন|মারা\s+যান|মৃত্যু)",
        r"(?:নিহত|মৃত্যু)\s*(?P<count>\d+)\s*(?:জন)?",
    ),
    "injury_count": (
        r"(?P<count>\d+)\s*(?:জন)?\s*(?:আহত|দগ্ধ)",
        r"(?:আহত|দগ্ধ)\s*(?P<count>\d+)\s*(?:জন)?",
    ),
    "arrest_count": (
        r"(?P<count>\d+)\s*(?:জন)?\s*(?:গ্রেপ্তার|গ্রেফতার|আটক)",
        r"(?:গ্রেপ্তার|গ্রেফতার|আটক)\s*(?P<count>\d+)\s*(?:জন)?",
    ),
}


def extract_bengali_metrics(text: str | None) -> dict[str, int]:
    cleaned = clean_bengali_text(text)
    metrics: dict[str, int] = {}
    for metric_name, patterns in METRIC_PATTERNS.items():
        values: list[int] = []
        for pattern in patterns:
            for match in re.finditer(pattern, cleaned):
                values.append(int(match.group("count")))
        if values:
            metrics[metric_name] = max(values)
    return metrics
