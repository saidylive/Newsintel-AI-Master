"""Admin-only runtime configuration.

Exposes the allowlisted, runtime-editable settings. Secrets never appear here —
they stay in the environment. A change takes effect immediately for consumers
that read through ``settings_service`` (e.g. the extraction provider factory).
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.auth_deps import require_admin
from app.db.session import get_db
from app.models.user import User
from app.services import settings_service

router = APIRouter(prefix="/admin/config", tags=["admin"], dependencies=[Depends(require_admin)])


class SettingUpdate(BaseModel):
    value: Any


@router.get("")
def list_settings(db: Session = Depends(get_db)) -> dict[str, Any]:
    return {"settings": settings_service.effective(db)}


@router.put("/{key}")
def update_setting(
    key: str,
    body: SettingUpdate,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
) -> dict[str, Any]:
    try:
        value = settings_service.set_value(db, key, body.value, updated_by=admin.email)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"key": key, "value": value, "source": "override"}


@router.delete("/{key}", status_code=status.HTTP_204_NO_CONTENT)
def reset_setting(key: str, db: Session = Depends(get_db)) -> None:
    try:
        settings_service.reset_value(db, key)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
