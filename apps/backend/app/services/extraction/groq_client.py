import json
import logging
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from app.core.config import get_settings
from app.models import Article
from app.schemas.extraction import ArticleEventExtractionResult
from app.services.bengali.text_utils import contains_bengali
from app.services.extraction.client import LLMExtractionClient, LLMExtractionError
from app.services.extraction.ollama_client import BENGALI_SYSTEM_PROMPT, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class GroqExtractionClient(LLMExtractionClient):
    provider_name = "groq"

    def __init__(self, client: Any | None = None, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.groq_model
        self.last_raw_response: dict | None = None
        if client is not None:
            self.client = client
            return

        if not settings.groq_api_key:
            raise LLMExtractionError("GROQ_API_KEY is not configured")

        try:
            from groq import Groq
        except ImportError as exc:
            raise LLMExtractionError("groq Python client is not installed") from exc

        self.client = Groq(api_key=settings.groq_api_key)

    def extract_events(self, article: Article | dict[str, Any]) -> ArticleEventExtractionResult:
        article_payload = self._article_payload(article)
        schema = ArticleEventExtractionResult.model_json_schema()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self._system_prompt(article_payload)},
                    {"role": "user", "content": self._user_prompt(article_payload)},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ArticleEventExtractionResult",
                        "strict": False,
                        "schema": schema,
                    },
                },
                temperature=0,
            )
        except Exception as exc:
            logger.exception("Groq extraction request failed")
            raise LLMExtractionError(f"Groq extraction request failed: {exc}") from exc

        raw_response = self._response_to_dict(response)
        content = self._message_content(response)
        self.last_raw_response = {
            "provider": self.provider_name,
            "model": self.model_name,
            "response": raw_response,
            "content": content,
        }

        try:
            parsed_json = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMExtractionError(f"Groq returned invalid JSON: {exc.msg}") from exc

        try:
            result = ArticleEventExtractionResult.model_validate(parsed_json)
        except ValidationError as exc:
            raise LLMExtractionError(f"Groq response failed schema validation: {exc}") from exc

        self.last_raw_response["parsed_output"] = result.model_dump(mode="json")
        return result

    @staticmethod
    def _article_payload(article: Article | dict[str, Any]) -> dict[str, Any]:
        if isinstance(article, dict):
            return {
                "id": article.get("id") or article.get("article_id"),
                "published_at": article.get("published_at"),
                "published_text": article.get("published_text"),
                "source": article.get("source"),
                "section": article.get("section"),
                "tags": article.get("tags"),
                "title": article.get("title"),
                "body": article.get("body"),
                "language": article.get("language"),
            }

        return {
            "id": article.id,
            "published_at": _serialize_datetime(article.published_at),
            "published_text": article.published_text,
            "source": article.source,
            "section": article.section,
            "tags": article.tags,
            "title": article.title,
            "body": article.body,
            "language": article.language,
        }

    @staticmethod
    def _system_prompt(article: dict[str, Any]) -> str:
        return BENGALI_SYSTEM_PROMPT if _is_bengali_article(article) else SYSTEM_PROMPT

    @staticmethod
    def _user_prompt(article: dict[str, Any]) -> str:
        if _is_bengali_article(article):
            return (
                f"source: {article.get('source') or ''}\n"
                f"section: {article.get('section') or ''}\n"
                f"tags: {_format_tags(article.get('tags'))}\n"
                f"published_at: {article.get('published_at') or ''}\n"
                f"published_text: {article.get('published_text') or ''}\n"
                f"title: {article.get('title') or ''}\n"
                f"body:\n{article.get('body') or ''}\n\n"
                "একটি ArticleEventExtractionResult JSON object return করুন। "
                f"article_id হিসেবে {article.get('id') or ''} ব্যবহার করুন। "
                "section ও tags শুধু hint হিসেবে ব্যবহার করুন; title/body-তে target event স্পষ্ট না থাকলে event তৈরি করবেন না। "
                "evidence_sentences অবশ্যই মূল বাংলা বাক্য হবে।"
            )
        return (
            f"Source: {article.get('source') or ''}\n"
            f"Section: {article.get('section') or ''}\n"
            f"Tags: {_format_tags(article.get('tags'))}\n"
            f"Published at: {article.get('published_at') or ''}\n"
            f"Published text: {article.get('published_text') or ''}\n"
            f"Title: {article.get('title') or ''}\n"
            f"Body:\n{article.get('body') or ''}\n\n"
            "Return one ArticleEventExtractionResult JSON object. "
            "Use source, section, and tags only as hints; do not create an event unless title/body clearly describe a target event. "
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
    def _message_content(response: Any) -> str:
        choices = getattr(response, "choices", None)
        if choices:
            content = getattr(choices[0].message, "content", None)
            if isinstance(content, str):
                return content
        if isinstance(response, dict):
            return response["choices"][0]["message"]["content"]
        raise LLMExtractionError("Groq response did not include choices[0].message.content")


def _serialize_datetime(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _is_bengali_article(article: dict[str, Any]) -> bool:
    if str(article.get("language") or "").lower() == "bn":
        return True
    return contains_bengali(f"{article.get('title') or ''}\n{article.get('body') or ''}")


def _format_tags(tags: Any) -> str:
    if isinstance(tags, list):
        return ", ".join(str(tag) for tag in tags)
    return str(tags or "")
