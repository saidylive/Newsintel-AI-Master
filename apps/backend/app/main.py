import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import (
    admin_config,
    admin_users,
    analytics,
    articles,
    audit,
    auth,
    events,
    extraction,
    health,
    kg,
    ml,
    pipeline,
    staging,
)
from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _seed_initial_admin() -> None:
    """Best-effort admin seed on startup. Never fatal: a missing or unreachable
    database (e.g. in unit tests that never touch Postgres) is logged, not raised."""
    try:
        from app.db.session import SessionLocal
        from app.services.auth_service import ensure_initial_admin

        with SessionLocal() as db:
            ensure_initial_admin(db)
    except Exception as exc:  # noqa: BLE001 - startup convenience, must not crash boot
        logger.warning("auth, initial admin seed skipped: %s", type(exc).__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    _seed_initial_admin()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, lifespan=_lifespan)

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(admin_users.router)
    app.include_router(admin_config.router)
    app.include_router(articles.router)
    app.include_router(extraction.router)
    app.include_router(events.router)
    app.include_router(kg.router)
    app.include_router(analytics.router)
    app.include_router(staging.router)
    app.include_router(audit.router)
    app.include_router(pipeline.router)
    app.include_router(ml.router)
    return app


app = create_app()
