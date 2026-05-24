"""LLM client layer for the staging pipeline.

Wraps the Groq / OpenAI SDKs **directly** (no backend imports per design
Q12 = B). Adds cost tracking, retries, and per-pass clients
(``Pass1Client``, ``Pass2Client``).
"""

from .base import ChatResult, LLMCall, LLMChatClient, LLMClientError
from .cost_tracker import CostTracker

__all__ = [
    "ChatResult",
    "CostTracker",
    "LLMCall",
    "LLMChatClient",
    "LLMClientError",
]
