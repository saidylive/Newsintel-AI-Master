from dataclasses import dataclass
from datetime import date

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.models import Article, NewsEvent


@dataclass(frozen=True)
class EventAnalyticsFilters:
    event_type: str | None = None
    event_subtype: str | None = None
    district: str | None = None
    division: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    source: str | None = None


class PostgresAnalyticsService:
    def __init__(self, db: Session):
        self.db = db

    def summary(self, filters: EventAnalyticsFilters) -> dict:
        stmt = self._base_aggregate_query(filters)
        row = self.db.execute(stmt).mappings().one()
        return dict(row)

    def by_district(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._bucket(NewsEvent.district, filters)

    def by_date(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._bucket(NewsEvent.event_date, filters)

    def by_event_type(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._bucket(NewsEvent.event_type, filters)

    def _bucket(self, bucket_column, filters: EventAnalyticsFilters) -> list[dict]:
        stmt = (
            select(
                bucket_column.label("key"),
                func.count(NewsEvent.id).label("event_count"),
                func.coalesce(func.sum(NewsEvent.death_count), 0).label("death_count"),
                func.coalesce(func.sum(NewsEvent.injury_count), 0).label("injury_count"),
                func.coalesce(func.sum(NewsEvent.arrest_count), 0).label("arrest_count"),
                func.coalesce(func.sum(NewsEvent.affected_count), 0).label("affected_count"),
            )
            .select_from(NewsEvent)
            # Outer join: incident-level events (from the promotion payload) have
            # no owning article; only the optional `source` filter needs Article.
            .outerjoin(Article)
            .group_by(bucket_column)
            .order_by(bucket_column)
        )
        stmt = self._apply_filters(stmt, filters)
        return [dict(row) for row in self.db.execute(stmt).mappings().all()]

    def _base_aggregate_query(self, filters: EventAnalyticsFilters) -> Select:
        stmt = (
            select(
                func.count(NewsEvent.id).label("event_count"),
                func.coalesce(func.sum(NewsEvent.death_count), 0).label("death_count"),
                func.coalesce(func.sum(NewsEvent.injury_count), 0).label("injury_count"),
                func.coalesce(func.sum(NewsEvent.arrest_count), 0).label("arrest_count"),
                func.coalesce(func.sum(NewsEvent.affected_count), 0).label("affected_count"),
            )
            .select_from(NewsEvent)
            # Outer join: see _bucket — incident events carry no article_id.
            .outerjoin(Article)
        )
        return self._apply_filters(stmt, filters)

    @staticmethod
    def _apply_filters(stmt: Select, filters: EventAnalyticsFilters) -> Select:
        if filters.event_type:
            stmt = stmt.where(NewsEvent.event_type == filters.event_type)
        if filters.event_subtype:
            stmt = stmt.where(NewsEvent.event_subtype == filters.event_subtype)
        if filters.district:
            stmt = stmt.where(NewsEvent.district == filters.district)
        if filters.division:
            stmt = stmt.where(NewsEvent.division == filters.division)
        if filters.start_date:
            stmt = stmt.where(NewsEvent.event_date >= filters.start_date)
        if filters.end_date:
            stmt = stmt.where(NewsEvent.event_date <= filters.end_date)
        if filters.source:
            stmt = stmt.where(Article.source == filters.source)
        return stmt
