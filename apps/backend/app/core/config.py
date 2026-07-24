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

    # ── Authentication ───────────────────────────────────────────────────────
    # JWT signing secret. The default is INSECURE and for local dev only — set a
    # strong random JWT_SECRET in production (e.g. `openssl rand -hex 32`).
    jwt_secret: str = "dev-insecure-secret-change-me-in-production-0000"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 14

    # Initial admin, seeded on startup when the users table is empty. Leave the
    # password unset in shared environments and create the admin out of band.
    initial_admin_email: str = "admin@newsintel.local"
    initial_admin_password: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
