from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import analytics_filters
from app.db.session import get_db
from app.schemas.analytics import AnalyticsBucket, AnalyticsSummary
from app.services.analytics.clickhouse import EventAnalyticsSyncService
from app.services.analytics.factory import AnalyticsService
from app.services.analytics.postgres_analytics import EventAnalyticsFilters

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary", response_model=AnalyticsSummary)
def summary(
    filters: Annotated[EventAnalyticsFilters, Depends(analytics_filters)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    return AnalyticsService(db).summary(filters)


@router.get("/by-district", response_model=list[AnalyticsBucket])
def by_district(
    filters: Annotated[EventAnalyticsFilters, Depends(analytics_filters)],
    db: Annotated[Session, Depends(get_db)],
) -> list[dict]:
    return AnalyticsService(db).by_district(filters)


@router.get("/by-date", response_model=list[AnalyticsBucket])
def by_date(
    filters: Annotated[EventAnalyticsFilters, Depends(analytics_filters)],
    db: Annotated[Session, Depends(get_db)],
) -> list[dict]:
    return AnalyticsService(db).by_date(filters)


@router.get("/by-event-type", response_model=list[AnalyticsBucket])
def by_event_type(
    filters: Annotated[EventAnalyticsFilters, Depends(analytics_filters)],
    db: Annotated[Session, Depends(get_db)],
) -> list[dict]:
    return AnalyticsService(db).by_event_type(filters)


@router.post("/clickhouse/create-table")
def create_clickhouse_table(db: Annotated[Session, Depends(get_db)]) -> dict:
    EventAnalyticsSyncService(db, enabled=True).create_table()
    return {"status": "ok"}


@router.post("/clickhouse/sync")
def sync_clickhouse_events(
    db: Annotated[Session, Depends(get_db)],
    limit: int = 500,
) -> dict:
    result = EventAnalyticsSyncService(db, enabled=True).sync_unsynced_events(limit=limit)
    return {
        "synced_count": result.synced_count,
        "skipped_duplicate_count": result.skipped_duplicate_count,
    }
