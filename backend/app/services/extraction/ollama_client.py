import json
import logging
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from app.core.config import get_settings
from app.models import Article
from app.schemas.extraction import ArticleEventExtractionResult
from app.services.extraction.client import LLMExtractionClient, LLMExtractionError

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a strict JSON news event extraction engine.

Target event types:
- road_accident
- crime
- fire_disaster
- unknown

Rules:
- Extract only explicit facts stated in the article.
- Do not guess missing values.
- Do not infer numbers. If a count is not explicitly stated, use null.
- Use null for unknown scalar values.
- Use empty lists when no entities or evidence sentences are explicitly available.
- Every extracted event must include evidence_sentences from the article text.
- Return has_event=false when there is no target event in the article.
- Output must match the supplied JSON schema exactly.
"""


class OllamaExtractionClient(LLMExtractionClient):
    provider_name = "ollama"

    def __init__(self, client: Any | None = None, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.ollama_model
        self.last_raw_response: dict | None = None
        if client is not None:
            self.client = client
            return

        try:
            import ollama
        except ImportError as exc:
            raise LLMExtractionError("ollama Python client is not installed") from exc

        self.client = ollama.Client(host=settings.ollama_host)

    def extract_events(self, article: Article | dict[str, Any]) -> ArticleEventExtractionResult:
        article_payload = self._article_payload(article)
        schema = ArticleEventExtractionResult.model_json_schema()
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._user_prompt(article_payload)},
                ],
                format=schema,
                options={"temperature": 0},
            )
        except Exception as exc:
            logger.exception("Ollama extraction request failed")
            raise LLMExtractionError(f"Ollama extraction request failed: {exc}") from exc

        raw_response = self._response_to_dict(response)
        content = self._message_content(raw_response)
        self.last_raw_response = {
            "provider": self.provider_name,
            "model": self.model_name,
            "response": raw_response,
            "content": content,
        }

        try:
            parsed_json = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMExtractionError(f"Ollama returned invalid JSON: {exc.msg}") from exc

        try:
            result = ArticleEventExtractionResult.model_validate(parsed_json)
        except ValidationError as exc:
            raise LLMExtractionError(f"Ollama response failed schema validation: {exc}") from exc

        self.last_raw_response["parsed_output"] = result.model_dump(mode="json")
        return result

    @staticmethod
    def _article_payload(article: Article | dict[str, Any]) -> dict[str, Any]:
        if isinstance(article, dict):
            return {
                "id": article.get("id") or article.get("article_id"),
                "published_at": article.get("published_at"),
                "title": article.get("title"),
                "body": article.get("body"),
            }

        return {
            "id": article.id,
            "published_at": _serialize_datetime(article.published_at),
            "title": article.title,
            "body": article.body,
        }

    @staticmethod
    def _user_prompt(article: dict[str, Any]) -> str:
        return (
            f"Published at: {article.get('published_at') or ''}\n"
            f"Title: {article.get('title') or ''}\n"
            f"Body:\n{article.get('body') or ''}\n\n"
            "Return one ArticleEventExtractionResult JSON object. "
            f"Use article_id: {article.get('id') or ''}."
        )

    @staticmethod
    def _response_to_dict(response: Any) -> dict:
        if hasattr(response, "model_dump"):
            return response.model_dump(mode="json")
        if isinstance(response, dict):
            return response
        return {"repr": repr(response)}

    @staticmethod
    def _message_content(response: dict[str, Any]) -> str:
        message = response.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        if isinstance(response.get("response"), str):
            return response["response"]
        raise LLMExtractionError("Ollama response did not include message.content")


def _serialize_datetime(value: datetime | None) -> str | None:
    return value.isoformat() if value else None
