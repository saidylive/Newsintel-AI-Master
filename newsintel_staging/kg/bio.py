"""Entity spans → BIO token tags (Phase 1: dataset conversion).

Pipeline:  entity texts (from the LLM) → character spans in the sentence
→ word tokens with char offsets → BIO tags aligned to those tokens.

Works identically for Bengali and English because tokenization is a
Unicode-aware regex (``\\w+`` matches Bengali letters) and span matching
is plain substring search — no language-specific code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# stdlib `re` \w does NOT match combining marks (Mn/Mc) — Bengali vowel signs
# (া ি ে) and the virama (্) would shatter words into fragments. Adding the
# full Bengali block ঀ-৿ to the word pattern keeps conjuncts whole.
# The danda (। ।) sits in the Devanagari block, so it still tokenizes
# as punctuation via the second alternative.
_WORD = r"[\wঀ-৿]"
_TOKEN_RE = re.compile(rf"{_WORD}+|[^{_WORD[1:-1]}\s]")

_BN_RANGE = re.compile(r"[ঀ-৿]")


# Sentence boundaries: danda (।), Latin terminators, or paragraph breaks.
# Shared by dataset generation (01) and whole-article inference (03/06) so
# training and inference see identically-segmented units.
_SENT_BOUNDARY = re.compile(r"(?<=[।!?\.])\s+|\n+")


def split_sentences(text: str, *, min_chars: int = 1) -> list[str]:
    """Split article text into sentence units (Bengali danda aware)."""
    parts = (p.strip() for p in _SENT_BOUNDARY.split(text or ""))
    return [p for p in parts if len(p) >= min_chars]


def bengali_ratio(text: str) -> float:
    """Fraction of word characters that are Bengali — cheap language signal."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _BN_RANGE.match(c)) / len(letters)


def tokenize_with_offsets(sentence: str) -> list[tuple[str, int, int]]:
    """``[(token, char_start, char_end), ...]`` — offsets index the sentence."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(sentence)]


@dataclass(slots=True)
class EntitySpan:
    start: int
    end: int
    entity_type: str
    text: str


def locate_entity_spans(
    sentence: str, entities: list[tuple[str, str]]
) -> tuple[list[EntitySpan], list[str]]:
    """Find non-overlapping character spans for ``(text, type)`` entities.

    - Every occurrence of an entity text is tagged (a sentence naming the
      same vehicle twice yields two spans).
    - Longer entity texts claim their characters first, so "Dhaka Medical
      College Hospital" wins over a bare "Dhaka" overlapping it.
    - Case-insensitive fallback handles Latin-case drift from the LLM.

    Returns ``(spans_sorted_by_start, warnings)``.
    """
    claimed: list[tuple[int, int]] = []
    spans: list[EntitySpan] = []
    warnings: list[str] = []
    lower = sentence.lower()

    def overlaps(a: int, b: int) -> bool:
        return any(a < e and b > s for s, e in claimed)

    for text, etype in sorted(set(entities), key=lambda x: -len(x[0])):
        if not text:
            continue
        haystack, needle = (
            (sentence, text) if text in sentence else (lower, text.lower())
        )
        found = False
        pos = haystack.find(needle)
        while pos != -1:
            end = pos + len(needle)
            if not overlaps(pos, end):
                claimed.append((pos, end))
                spans.append(
                    EntitySpan(start=pos, end=end, entity_type=etype,
                               text=sentence[pos:end])
                )
                found = True
            pos = haystack.find(needle, pos + 1)
        if not found:
            warnings.append(f"no free span for: {text!r} ({etype})")

    return sorted(spans, key=lambda s: s.start), warnings


def spans_to_bio(
    sentence: str, spans: list[EntitySpan]
) -> tuple[list[str], list[str]]:
    """Convert character spans into ``(tokens, bio_tags)``.

    A token is inside a span when its character range overlaps it;
    the first overlapping token gets ``B-TYPE``, the rest ``I-TYPE``.
    """
    tokens = tokenize_with_offsets(sentence)
    words = [t for t, _, _ in tokens]
    tags = ["O"] * len(tokens)

    for span in spans:
        first = True
        for i, (_, t_start, t_end) in enumerate(tokens):
            if t_start < span.end and t_end > span.start:
                tags[i] = f"{'B' if first else 'I'}-{span.entity_type}"
                first = False
    return words, tags


def build_label_list(entity_types: tuple[str, ...]) -> list[str]:
    """Canonical label order: O first, then B-/I- pairs per type."""
    labels = ["O"]
    for t in entity_types:
        labels.extend([f"B-{t}", f"I-{t}"])
    return labels
