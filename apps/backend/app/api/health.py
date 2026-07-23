"""Liveness and readiness probes.

``/healthz`` answers "is this process up?" and must never touch a dependency —
a load balancer uses it to decide whether to restart the container, so making
it depend on PostgreSQL would turn a database blip into a restart loop.

``/readyz`` answers "can this process serve traffic?" and does check the
database. A failing readiness probe should remove the instance from rotation,
not kill it.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response, status
from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import SessionLocal

router = APIRouter(tags=["health"])


@router.get("/healthz", summary="Liveness probe")
def healthz() -> dict[str, Any]:
    settings = get_settings()
    return {"status": "ok", "service": settings.app_name}


@router.get("/readyz", summary="Readiness probe")
def readyz(response: Response) -> dict[str, Any]:
    checks: dict[str, str] = {}

    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001 - the probe reports, it does not raise
        checks["database"] = f"error: {type(exc).__name__}"

    ready = all(v == "ok" for v in checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if ready else "not ready", "checks": checks}
