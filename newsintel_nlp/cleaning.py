"""Bangla news text cleaning utilities."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

from .schemas import CleanedArticle


BANGLA_DIGIT_MAP = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
WHITESPACE_RE = re.compile(r"\s+")
BOILERPLATE_PATTERNS = [
    r"বিজ্ঞাপন",
    r"(?im)^\s*বিজ্ঞাপন\s*$",
    r"বিস্তারিত পড়ুন",
    r"বিস্তারিত পড়ুন",
    r"(?im)^\s*আরও পড়ুন.*$",
    r"(?im)^\s*আরও পড়ুন.*$",
    r"(?im)^\s*শেয়ার করুন.*$",
    r"(?im)^\s*শেয়ার করুন.*$",
    r"(?im)^\s*ফেসবুকে.*$",
    r"(?im)^\s*প্রথম আলো.*প্রতিবেদন.*$",
    r"(?im)^\s*সূত্র[:：].*$",
    r"(?im)^\s*source[:：].*$",
]


class BanglaTextCleaner:
    """Clean Bangla news articles without mutating original payloads."""

    def clean_text(self, text: Any) -> str:
        if text is None:
            return ""
        value = str(text)
        value = html.unescape(value)
        value = HTML_TAG_RE.sub(" ", value)
        value = unicodedata.normalize("NFC", value)
        value = INVISIBLE_RE.sub("", value)
        value = URL_RE.sub(" ", value)
        for pattern in BOILERPLATE_PATTERNS:
            value = re.sub(pattern, " ", value)
        value = value.translate(BANGLA_DIGIT_MAP)
        return self.normalize_whitespace(value)

    def clean_tags(self, tags: Any) -> list[str]:
        if tags is None:
            return []
        if isinstance(tags, str):
            raw_tags = [part.strip() for part in re.split(r"[,|;]", tags)]
        elif isinstance(tags, (list, tuple, set)):
            raw_tags = [str(tag) for tag in tags]
        else:
            raw_tags = [str(tags)]
        return [tag for tag in (self.clean_text(tag) for tag in raw_tags) if tag]

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        return WHITESPACE_RE.sub(" ", text).strip()

    def clean_article(self, article: dict[str, Any]) -> CleanedArticle:
        original_body = "" if article.get("body") is None else str(article.get("body"))
        return CleanedArticle(
            id=None if article.get("id") is None else str(article.get("id")),
            external_id=None if article.get("external_id") is None else str(article.get("external_id")),
            url=article.get("url"),
            title=self.clean_text(article.get("title")),
            section=self.clean_text(article.get("section")),
            tags=self.clean_tags(article.get("tags")),
            published_at=article.get("published_at") or article.get("published_iso"),
            published_iso=article.get("published_iso"),
            body=self.clean_text(original_body),
            original_body=original_body,
        )
