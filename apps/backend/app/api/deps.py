from datetime import date

from fastapi import Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.analytics.postgres_analytics import EventAnalyticsFilters


DbSession = Depends(get_db)


def analytics_filters(
    event_type: str | None = None,
    event_subtype: str | None = None,
    district: str | None = None,
    division: str | None = None,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    source: str | None = None,
) -> EventAnalyticsFilters:
    return EventAnalyticsFilters(
        event_type=event_type,
        event_subtype=event_subtype,
        district=district,
        division=division,
        start_date=start_date,
        end_date=end_date,
        source=source,
    )
