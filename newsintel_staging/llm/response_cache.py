"""LLM response cache — backed by ``llm_calls.jsonl``.

The cost log already records every LLM call with its ``request_hash``.
Stage C-β added ``response_content`` to the log row. Together that gives
us a content-addressable cache "for free" — no separate cache file, no
separate eviction policy.

Usage::

    cache = ResponseCache.from_log(paths.llm_calls_log)
    content = cache.get(request_hash)  # str or None
    if content is None:
        # call LLM, then `tracker.log(call)` updates the on-disk cache too
        ...

Properties:

- **Read-once index**: the JSONL log is scanned a single time at load and
  held in a ``{hash: content}`` dict. Lookups are O(1).
- **No eviction**: the cache lives as long as the JSONL log. Re-running
  recovery / pipeline always benefits from prior runs.
- **Hash collision policy**: last-write-wins (later log rows overwrite
  earlier ones with the same hash — useful when prompt iteration changes
  the response).
- **Cache-hit logging**: callers should log a synthetic ``cache_hit``
  row via the tracker so the dashboard can compute hit rate.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CacheStats:
    """Per-session cache hits/misses — for analytics."""

    lookups: int = 0
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


class ResponseCache:
    """In-memory ``{request_hash: response_content}`` index over the call log."""

    def __init__(self, mapping: dict[str, str] | None = None) -> None:
        self._mapping: dict[str, str] = dict(mapping or {})
        self.stats = CacheStats()

    @classmethod
    def from_log(cls, log_path: Path) -> "ResponseCache":
        """Scan ``llm_calls.jsonl`` to build the lookup index.

        Skips rows without a ``request_hash`` (e.g., cache_hit markers, error
        rows) and without ``response_content`` (older rows from before the
        cache was wired in).
        """
        mapping: dict[str, str] = {}
        if not log_path.is_file():
            return cls(mapping)
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                h = row.get("request_hash")
                content = row.get("response_content")
                if h and content:
                    # last-write-wins: later runs of the same prompt overwrite older content
                    mapping[h] = content
        logger.info("ResponseCache loaded %d entries from %s", len(mapping), log_path)
        return cls(mapping)

    @classmethod
    def disabled(cls) -> "ResponseCache":
        """A cache that never hits — useful for tests and for opting out."""
        return cls({})

    # ------------------------------------------------------------------ #
    # Lookup
    # ------------------------------------------------------------------ #

    def get(self, request_hash: str) -> str | None:
        """Return cached response_content for the hash, or ``None``."""
        self.stats.lookups += 1
        content = self._mapping.get(request_hash)
        if content is not None:
            self.stats.hits += 1
        else:
            self.stats.misses += 1
        return content

    def put(self, request_hash: str, response_content: str) -> None:
        """Update the in-memory index (call after every successful LLM call)."""
        if request_hash and response_content:
            self._mapping[request_hash] = response_content

    def __len__(self) -> int:
        return len(self._mapping)

    def __contains__(self, request_hash: str) -> bool:
        return request_hash in self._mapping
