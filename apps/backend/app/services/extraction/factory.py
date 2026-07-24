from typing import TYPE_CHECKING

from app.core.config import get_settings
from app.services.extraction.client import LLMExtractionClient
from app.services.extraction.fake_client import FakeExtractionClient
from app.services.extraction.groq_client import GroqExtractionClient
from app.services.extraction.ollama_client import OllamaExtractionClient
from app.services.extraction.openai_client import OpenAIExtractionClient
from app.services.extraction.openrouter_client import OpenRouterExtractionClient

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def create_extraction_client(
    provider: str | None = None, db: "Session | None" = None
) -> LLMExtractionClient:
    """Build the extraction client for the active provider.

    Resolution order: an explicit ``provider`` argument, then the runtime
    override set in the admin panel (when a ``db`` session is supplied), then the
    ``LLM_PROVIDER`` environment default. Passing ``db`` is what lets a config
    change in the UI take effect without a redeploy.
    """
    settings = get_settings()
    if provider is None and db is not None:
        try:
            from app.services import settings_service

            provider = settings_service.get_value(db, "llm_provider")
        except Exception:
            provider = None
    selected_provider = (provider or settings.llm_provider).lower().strip()

    if selected_provider == "fake":
        return FakeExtractionClient()
    if selected_provider == "ollama":
        return OllamaExtractionClient()
    if selected_provider == "groq":
        return GroqExtractionClient()
    if selected_provider == "openai":
        return OpenAIExtractionClient()
    if selected_provider == "openrouter":
        return OpenRouterExtractionClient()

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider or settings.llm_provider}")
