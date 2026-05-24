"""LLM client layer for the staging pipeline.

Wraps the Groq / OpenAI SDKs **directly** (no backend imports per design
Q12 = B). Adds cost tracking, retries, and per-pass clients
(``Pass1Client``, ``Pass2Client``).
"""

from .base import ChatResult, LLMCall, LLMChatClient, LLMClientError, compute_request_hash
from .cost_tracker import CostTracker
from .pass1_fallback_client import (
    DEFAULT_FALLBACK_CONFIDENCE_THRESHOLD,
    Pass1FallbackClient,
)
from .response_cache import CacheStats, ResponseCache

__all__ = [
    "CacheStats",
    "ChatResult",
    "CostTracker",
    "DEFAULT_FALLBACK_CONFIDENCE_THRESHOLD",
    "LLMCall",
    "LLMChatClient",
    "LLMClientError",
    "Pass1FallbackClient",
    "ResponseCache",
    "compute_request_hash",
]
