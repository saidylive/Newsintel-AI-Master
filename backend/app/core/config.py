from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "NewsIntel AI"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/newsintel_ai"
    redis_url: str = "redis://localhost:6379/0"
    analytics_backend: str = "postgres"
    llm_provider: str = "fake"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    openrouter_api_key: str | None = None
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct"
    openrouter_site_url: str = ""
    openrouter_site_name: str = "NewsIntel"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    extraction_max_attempts: int = 3
    clickhouse_host: str = "localhost"
    clickhouse_port: int = 8123
    clickhouse_user: str = "default"
    clickhouse_password: str = ""
    clickhouse_database: str = "default"


@lru_cache
def get_settings() -> Settings:
    return Settings()
