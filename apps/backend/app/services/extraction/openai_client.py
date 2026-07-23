import logging
from typing import Any

from openai import APIError, OpenAI, OpenAIError

from app.core.config import get_settings
from app.models import Article
from app.schemas.extraction import ArticleEventExtractionResult
from app.services.extraction.client import LLMExtractionClient, LLMExtractionError

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You extract structured public-safety events from news articles.

Rules:
- Extract only explicit facts stated in the article text.
- Supported event_type values are road_accident, crime, and fire_disaster.
- Return has_event=false when the article contains no supported target event.
- Include evidence_sentences copied or tightly trimmed from the article for every extracted event.
- Never infer unknown counts, dates, locations, entities, or money amounts.
- Use null for unknown scalar values.
- Use empty lists for unknown entity/evidence lists.
- Do not extract general background, predictions, opinions, or unrelated statistics as events.
"""


class OpenAIExtractionClient(LLMExtractionClient):
    provider_name = "openai"

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.openai_api_key:
            raise LLMExtractionError("OPENAI_API_KEY is not configured")
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model_name = settings.openai_model
        self.last_raw_response: dict | None = None

    def extract_events(self, article: Article) -> ArticleEventExtractionResult:
        try:
            response = self.client.responses.parse(
                model=self.model_name,
                text_format=ArticleEventExtractionResult,
                instructions=SYSTEM_PROMPT,
                input=[
                    {
                        "role": "user",
                        "content": (
                            f"Article ID: {article.id}\n"
                            f"Title: {article.title or ''}\n"
                            f"Source: {article.source or ''}\n"
                            f"Published at: {article.published_at or ''}\n\n"
                            f"Body:\n{article.body}"
                        ),
                    },
                ],
            )
        except (APIError, OpenAIError) as exc:
            logger.exception("OpenAI extraction request failed", extra={"article_id": article.id})
            raise LLMExtractionError(f"OpenAI extraction request failed: {exc}") from exc
        except Exception as exc:
            logger.exception("OpenAI extraction parsing failed", extra={"article_id": article.id})
            raise LLMExtractionError(f"OpenAI extraction parsing failed: {exc}") from exc

        raw_response = self._response_to_dict(response)
        output_text = getattr(response, "output_text", None)
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            self.last_raw_response = raw_response
            raise LLMExtractionError("OpenAI extraction response did not include parsed output")

        try:
            result = ArticleEventExtractionResult.model_validate(parsed)
        except Exception as exc:
            self.last_raw_response = raw_response
            raise LLMExtractionError(f"OpenAI parsed output failed schema validation: {exc}") from exc

        self.last_raw_response = {
            "provider": self.provider_name,
            "model": self.model_name,
            "response_id": getattr(response, "id", None),
            "output_text": output_text,
            "parsed_output": result.model_dump(mode="json"),
            "provider_response": raw_response,
        }
        return result

    @staticmethod
    def _response_to_dict(response: Any) -> dict:
        if hasattr(response, "model_dump"):
            return response.model_dump(mode="json")
        if isinstance(response, dict):
            return response
        return {"repr": repr(response)}
