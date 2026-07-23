from fastapi import FastAPI

from app.api import (
    analytics,
    articles,
    audit,
    events,
    extraction,
    health,
    ml,
    pipeline,
    staging,
)
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name)
    app.include_router(health.router)
    app.include_router(articles.router)
    app.include_router(extraction.router)
    app.include_router(events.router)
    app.include_router(analytics.router)
    app.include_router(staging.router)
    app.include_router(audit.router)
    app.include_router(pipeline.router)
    app.include_router(ml.router)
    return app


app = create_app()
