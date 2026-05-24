from fastapi import FastAPI

from app.api import analytics, articles, events, extraction, staging
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name)
    app.include_router(articles.router)
    app.include_router(extraction.router)
    app.include_router(events.router)
    app.include_router(analytics.router)
    app.include_router(staging.router)
    return app


app = create_app()
