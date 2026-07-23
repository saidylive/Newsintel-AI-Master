from abc import ABC, abstractmethod

from typing import Any

from app.models import Article
from app.schemas.extraction import ArticleEventExtractionResult


class LLMExtractionError(RuntimeError):
    pass


class LLMExtractionClient(ABC):
    model_name: str
    provider_name: str = "unknown"
    last_raw_response: dict | None = None

    @abstractmethod
    def extract_events(self, article: Article | dict[str, Any]) -> ArticleEventExtractionResult:
        raise NotImplementedError

    def raw_response_for_staging(self, result: ArticleEventExtractionResult) -> dict:
        return self.last_raw_response or result.model_dump(mode="json")
