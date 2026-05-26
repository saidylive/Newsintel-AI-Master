from app.core.config import get_settings
from app.services.extraction.client import LLMExtractionClient
from app.services.extraction.fake_client import FakeExtractionClient
from app.services.extraction.groq_client import GroqExtractionClient
from app.services.extraction.ollama_client import OllamaExtractionClient
from app.services.extraction.openai_client import OpenAIExtractionClient
from app.services.extraction.openrouter_client import OpenRouterExtractionClient


def create_extraction_client(provider: str | None = None) -> LLMExtractionClient:
    settings = get_settings()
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
