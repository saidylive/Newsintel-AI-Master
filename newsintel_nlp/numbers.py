"""Bangla number normalization and numeric mention extraction."""

from __future__ import annotations

import re
from typing import Any

from .cleaning import BANGLA_DIGIT_MAP
from .schemas import NumericMention


NUMBER_WORDS: dict[str, float] = {
    "শূন্য": 0,
    "এক": 1,
    "একজন": 1,
    "দুই": 2,
    "দুজন": 2,
    "তিন": 3,
    "তিনজন": 3,
    "চার": 4,
    "চারজন": 4,
    "পাঁচ": 5,
    "পাঁচজন": 5,
    "ছয়": 6,
    "ছয়": 6,
    "ছয়জন": 6,
    "ছয়জন": 6,
    "সাত": 7,
    "সাতজন": 7,
    "আট": 8,
    "আটজন": 8,
    "নয়": 9,
    "নয়": 9,
    "নয়জন": 9,
    "নয়জন": 9,
    "দশ": 10,
    "এগারো": 11,
    "বারো": 12,
    "তেরো": 13,
    "চৌদ্দ": 14,
    "পনেরো": 15,
    "ষোল": 16,
    "সতেরো": 17,
    "আঠারো": 18,
    "উনিশ": 19,
    "বিশ": 20,
    "ত্রিশ": 30,
    "চল্লিশ": 40,
    "পঞ্চাশ": 50,
    "ষাট": 60,
    "সত্তর": 70,
    "আশি": 80,
    "নব্বই": 90,
    "শত": 100,
}

SCALES = {"হাজার": 1_000, "লাখ": 100_000, "কোটি": 10_000_000}

UNITS = [
    "জন",
    "টাকা",
    "শতাংশ",
    "হেক্টর",
    "একর",
    "কিলোমিটার",
    "কিমি",
    "টন",
    "মণ",
    "কেজি",
    "দিন",
    "ঘণ্টা",
    "ঘন্টা",
    "বছর",
    "শিক্ষার্থী",
    "মামলা",
    "আসামি",
    "নিহত",
    "আহত",
]

NUMBER_PATTERN = r"(?:\d+(?:\.\d+)?|[০-৯]+(?:\.[০-৯]+)?|" + "|".join(map(re.escape, NUMBER_WORDS)) + r")"
WORD_NUMBER_PATTERN = (
    r"(?<![\u0980-\u09FF])(?:"
    + "|".join(map(re.escape, sorted(NUMBER_WORDS, key=len, reverse=True)))
    + r")(?![\u0980-\u09FF])"
)
NUMBER_PATTERN = r"(?:\d+(?:\.\d+)?|" + WORD_NUMBER_PATTERN + r")"
SCALE_PATTERN = "|".join(map(re.escape, SCALES))
UNIT_PATTERN = "|".join(map(re.escape, UNITS))


class BanglaNumberNormalizer:
    """Normalize Bangla numeric expressions and extract numeric mentions."""

    def normalize_digits(self, text: Any) -> str:
        return "" if text is None else str(text).translate(BANGLA_DIGIT_MAP)

    def word_to_number(self, token: str) -> float | None:
        return NUMBER_WORDS.get(token.strip())

    def parse_number_token(self, token: str) -> float | None:
        normalized = self.normalize_digits(token).strip()
        if normalized in NUMBER_WORDS:
            return NUMBER_WORDS[normalized]
        try:
            return float(normalized)
        except ValueError:
            return None

    def normalize_expression_value(self, number_text: str, scale_text: str | None = None) -> float | None:
        value = self.parse_number_token(number_text)
        if value is None:
            return None
        if scale_text:
            value *= SCALES[scale_text]
        return value

    def replace_number_words(self, text: Any) -> str:
        value = self.normalize_digits(text)
        for word in sorted(NUMBER_WORDS, key=len, reverse=True):
            value = re.sub(rf"(?<!\S){re.escape(word)}(?!\S)", str(int(NUMBER_WORDS[word])), value)
        return value

    def normalize_number_expressions(self, text: Any) -> str:
        value = self.normalize_digits(text)

        def repl(match: re.Match[str]) -> str:
            normalized = self.normalize_expression_value(match.group("number"), match.group("scale"))
            if normalized is None:
                return match.group(0)
            rendered = str(int(normalized)) if normalized.is_integer() else str(normalized)
            unit = match.group("unit") or ""
            return f"{rendered} {unit}".strip()

        pattern = re.compile(
            rf"(?P<number>{NUMBER_PATTERN})\s*(?P<scale>{SCALE_PATTERN})?\s*(?P<unit>{UNIT_PATTERN})?"
        )
        return pattern.sub(repl, value)

    def extract_numeric_mentions(self, text: Any, context_window: int = 45) -> list[NumericMention]:
        value = self.normalize_digits(text)
        pattern = re.compile(
            rf"(?P<number>{NUMBER_PATTERN})\s*(?P<scale>{SCALE_PATTERN})?\s*(?P<unit>{UNIT_PATTERN})?"
        )
        mentions: list[NumericMention] = []
        for match in pattern.finditer(value):
            raw = match.group(0).strip()
            if not raw:
                continue
            normalized = self.normalize_expression_value(match.group("number"), match.group("scale"))
            if normalized is None:
                continue
            start, end = match.span()
            context_start = max(0, start - context_window)
            context_end = min(len(value), end + context_window)
            mentions.append(
                NumericMention(
                    original_text=raw,
                    normalized_value=normalized,
                    unit=match.group("unit"),
                    context=value[context_start:context_end].strip(),
                    start=start,
                    end=end,
                )
            )
        return mentions
