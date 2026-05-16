import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models import Article, NewsEvent
from app.services.analytics.postgres_analytics import EventAnalyticsFilters

logger = logging.getLogger(__name__)


CREATE_FACT_NEWS_EVENTS_SQL = """
CREATE TABLE IF NOT EXISTS fact_news_events (
    event_id UInt64,
    article_id UInt64,
    event_type LowCardinality(String),
    event_subtype LowCardinality(String),
    event_date Date,
    source LowCardinality(String),
    country LowCardinality(String),
    division LowCardinality(String),
    district LowCardinality(String),
    upazila LowCardinality(String),
    death_count UInt32,
    injury_count UInt32,
    arrest_count UInt32,
    affected_count UInt32,
    victim_count UInt32,
    suspect_count UInt32,
    vehicle_count UInt32,
    money_amount Float64,
    confidence Float32,
    created_at DateTime
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(event_date)
ORDER BY (event_type, event_date, district, event_subtype)
"""


class ClickHouseUnavailableError(RuntimeError):
    pass


class ClickHouseClient(Protocol):
    def command(self, query: str, parameters: dict | None = None) -> Any:
        ...

    def query(self, query: str, parameters: dict | None = None) -> Any:
        ...

    def insert(
        self,
        table: str,
        data: list[tuple],
        column_names: list[str],
    ) -> Any:
        ...


def get_clickhouse_client() -> ClickHouseClient:
    try:
        import clickhouse_connect
    except ImportError as exc:
        raise ClickHouseUnavailableError("clickhouse-connect is not installed") from exc

    settings = get_settings()
    return clickhouse_connect.get_client(
        host=settings.clickhouse_host,
        port=settings.clickhouse_port,
        username=settings.clickhouse_user,
        password=settings.clickhouse_password,
        database=settings.clickhouse_database,
    )


@dataclass(frozen=True)
class ClickHouseSyncResult:
    synced_count: int
    skipped_duplicate_count: int


class EventAnalyticsSyncService:
    fact_columns = [
        "event_id",
        "article_id",
        "event_type",
        "event_subtype",
        "event_date",
        "source",
        "country",
        "division",
        "district",
        "upazila",
        "death_count",
        "injury_count",
        "arrest_count",
        "affected_count",
        "victim_count",
        "suspect_count",
        "vehicle_count",
        "money_amount",
        "confidence",
        "created_at",
    ]

    def __init__(
        self,
        db: Session,
        client: ClickHouseClient | None = None,
        enabled: bool | None = None,
    ):
        self.db = db
        self.client = client
        self.enabled = get_settings().analytics_backend.lower() == "clickhouse" if enabled is None else enabled

    def create_table(self) -> None:
        if not self.enabled:
            return
        self._client().command(CREATE_FACT_NEWS_EVENTS_SQL)

    def sync_event(self, event: NewsEvent) -> bool:
        if not self.enabled:
            return False

        self.create_table()
        if self._event_exists(event.id):
            logger.info("Skipping duplicate ClickHouse event sync", extra={"event_id": event.id})
            return False

        self._client().insert(
            "fact_news_events",
            [self._event_to_fact_row(event)],
            column_names=self.fact_columns,
        )
        logger.info("Synced event to ClickHouse", extra={"event_id": event.id})
        return True

    def sync_unsynced_events(self, limit: int = 500) -> ClickHouseSyncResult:
        if not self.enabled:
            return ClickHouseSyncResult(synced_count=0, skipped_duplicate_count=0)

        self.create_table()
        events = self.db.scalars(select(NewsEvent).order_by(NewsEvent.id.asc()).limit(limit)).all()
        synced_count = 0
        duplicate_count = 0
        for event in events:
            if self.sync_event(event):
                synced_count += 1
            else:
                duplicate_count += 1
        return ClickHouseSyncResult(synced_count, duplicate_count)

    def _event_exists(self, event_id: int) -> bool:
        result = self._client().query(
            "SELECT count() AS count FROM fact_news_events WHERE event_id = {event_id:UInt64}",
            parameters={"event_id": int(event_id)},
        )
        row = result.result_rows[0] if result.result_rows else (0,)
        return int(row[0]) > 0

    def _event_to_fact_row(self, event: NewsEvent) -> tuple:
        article = event.article or self.db.get(Article, event.article_id)
        created_at = _datetime_or_now(event.created_at)
        return (
            int(event.id),
            int(event.article_id),
            event.event_type or "",
            event.event_subtype or "",
            _date_for_clickhouse(event.event_date, created_at),
            (article.source if article else None) or "",
            event.country or "",
            event.division or "",
            event.district or "",
            event.upazila or "",
            _uint(event.death_count),
            _uint(event.injury_count),
            _uint(event.arrest_count),
            _uint(event.affected_count),
            _uint(event.victim_count),
            _uint(event.suspect_count),
            _uint(event.vehicle_count),
            _float(event.money_amount),
            _float(event.confidence),
            created_at.replace(tzinfo=None),
        )

    def _client(self) -> ClickHouseClient:
        if self.client is None:
            self.client = get_clickhouse_client()
        return self.client


class ClickHouseAnalyticsService:
    def __init__(self, client: ClickHouseClient | None = None):
        self.client = client

    def summary(self, filters: EventAnalyticsFilters) -> dict:
        where_sql, params = self._where_clause(filters)
        result = self._client().query(
            f"""
            SELECT
                count() AS event_count,
                coalesce(sum(death_count), 0) AS death_count,
                coalesce(sum(injury_count), 0) AS injury_count,
                coalesce(sum(arrest_count), 0) AS arrest_count,
                coalesce(sum(affected_count), 0) AS affected_count
            FROM fact_news_events
            {where_sql}
            """,
            parameters=params,
        )
        return self._row_to_dict(result)[0]

    def by_district(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._bucket("district", filters)

    def by_date(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._bucket("event_date", filters)

    def by_event_type(self, filters: EventAnalyticsFilters) -> list[dict]:
        return self._bucket("event_type", filters)

    def _bucket(self, bucket_column: str, filters: EventAnalyticsFilters) -> list[dict]:
        where_sql, params = self._where_clause(filters)
        result = self._client().query(
            f"""
            SELECT
                {bucket_column} AS key,
                count() AS event_count,
                coalesce(sum(death_count), 0) AS death_count,
                coalesce(sum(injury_count), 0) AS injury_count,
                coalesce(sum(arrest_count), 0) AS arrest_count,
                coalesce(sum(affected_count), 0) AS affected_count
            FROM fact_news_events
            {where_sql}
            GROUP BY {bucket_column}
            ORDER BY {bucket_column}
            """,
            parameters=params,
        )
        return self._row_to_dict(result)

    @staticmethod
    def _where_clause(filters: EventAnalyticsFilters) -> tuple[str, dict]:
        clauses: list[str] = []
        params: dict[str, Any] = {}

        if filters.event_type:
            clauses.append("event_type = {event_type:String}")
            params["event_type"] = filters.event_type
        if filters.event_subtype:
            clauses.append("event_subtype = {event_subtype:String}")
            params["event_subtype"] = filters.event_subtype
        if filters.district:
            clauses.append("district = {district:String}")
            params["district"] = filters.district
        if filters.division:
            clauses.append("division = {division:String}")
            params["division"] = filters.division
        if filters.start_date:
            clauses.append("event_date >= {start_date:Date}")
            params["start_date"] = filters.start_date
        if filters.end_date:
            clauses.append("event_date <= {end_date:Date}")
            params["end_date"] = filters.end_date
        if filters.source:
            clauses.append("source = {source:String}")
            params["source"] = filters.source

        if not clauses:
            return "", params
        return "WHERE " + " AND ".join(clauses), params

    @staticmethod
    def _row_to_dict(result: Any) -> list[dict]:
        columns = list(getattr(result, "column_names", []))
        return [dict(zip(columns, row, strict=False)) for row in result.result_rows]

    def _client(self) -> ClickHouseClient:
        if self.client is None:
            self.client = get_clickhouse_client()
        return self.client


def _uint(value: int | None) -> int:
    return max(0, int(value or 0))


def _float(value: Decimal | float | int | None) -> float:
    return float(value or 0)


def _datetime_or_now(value: datetime | None) -> datetime:
    return value or datetime.now(UTC)


def _date_for_clickhouse(event_date: date | None, created_at: datetime) -> date:
    return event_date or created_at.date()
