import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services.analytics.clickhouse import ClickHouseAnalyticsService
from app.services.analytics.postgres_analytics import EventAnalyticsFilters, PostgresAnalyticsService

logger = logging.getLogger(__name__)


class AnalyticsService:
    def __init__(self, db: Session):
        self.db = db
        self.settings = get_settings()
        self.postgres = PostgresAnalyticsService(db)

    def summary(self, filters: EventAnalyticsFilters) -> dict:
        return self._run("summary", filters)

    def by_district(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._run("by_district", filters)

    def by_date(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._run("by_date", filters)

    def by_event_type(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._run("by_event_type", filters)

    def _run(self, method_name: str, filters: EventAnalyticsFilters) -> Any:
        if self.settings.analytics_backend.lower() != "clickhouse":
            return getattr(self.postgres, method_name)(filters)

        try:
            clickhouse = ClickHouseAnalyticsService()
            method: Callable[[EventAnalyticsFilters], Any] = getattr(clickhouse, method_name)
            return method(filters)
        except Exception:
            logger.exception(
                "ClickHouse analytics failed; falling back to PostgreSQL",
                extra={"method": method_name},
            )
            return getattr(self.postgres, method_name)(filters)
