from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import EventEntity, EventEvidence, NewsEvent
from app.schemas.events import EventEntityRead, EventEvidenceRead, NewsEventRead

router = APIRouter(prefix="/events", tags=["events"])


@router.get("", response_model=list[NewsEventRead], response_model_exclude={"members"})
def list_events(
    db: Annotated[Session, Depends(get_db)],
    event_type: str | None = None,
    district: str | None = None,
    # The dashboards aggregate the full incident set client-side; the cap is
    # generous so a single fetch covers it. `members` is excluded from the list
    # payload (only the detail view needs it) to keep the response light.
    limit: int = Query(default=100, ge=1, le=10000),
    offset: int = Query(default=0, ge=0),
) -> list[NewsEvent]:
    stmt = select(NewsEvent).order_by(NewsEvent.id.desc()).offset(offset).limit(limit)
    if event_type:
        stmt = stmt.where(NewsEvent.event_type == event_type)
    if district:
        stmt = stmt.where(NewsEvent.district == district)
    return list(db.scalars(stmt).all())


@router.get("/{event_id}", response_model=NewsEventRead)
def get_event(event_id: int, db: Annotated[Session, Depends(get_db)]) -> NewsEvent:
    event = db.get(NewsEvent, event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.get("/{event_id}/entities", response_model=list[EventEntityRead])
def get_event_entities(event_id: int, db: Annotated[Session, Depends(get_db)]) -> list[EventEntity]:
    return list(db.scalars(select(EventEntity).where(EventEntity.event_id == event_id)).all())


@router.get("/{event_id}/evidence", response_model=list[EventEvidenceRead])
def get_event_evidence(event_id: int, db: Annotated[Session, Depends(get_db)]) -> list[EventEvidence]:
    return list(db.scalars(select(EventEvidence).where(EventEvidence.event_id == event_id)).all())
