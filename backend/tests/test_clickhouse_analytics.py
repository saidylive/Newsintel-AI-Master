from datetime import date
from types import SimpleNamespace

from app.models import Article, NewsEvent
from app.services.analytics import factory
from app.services.analytics.clickhouse import ClickHouseAnalyticsService, EventAnalyticsSyncService
from app.services.analytics.postgres_analytics import EventAnalyticsFilters


class FakeQueryResult:
    def __init__(self, column_names: list[str], result_rows: list[tuple]):
        self.column_names = column_names
        self.result_rows = result_rows


class FakeClickHouseClient:
    def __init__(self, existing_ids: set[int] | None = None):
        self.existing_ids = existing_ids or set()
        self.commands: list[str] = []
        self.inserts: list[tuple[str, list[tuple], list[str]]] = []
        self.queries: list[tuple[str, dict | None]] = []

    def command(self, query: str, parameters: dict | None = None):
        self.commands.append(query)

    def query(self, query: str, parameters: dict | None = None):
        self.queries.append((query, parameters))
        if "WHERE event_id" in query:
            count = 1 if parameters and parameters["event_id"] in self.existing_ids else 0
            return FakeQueryResult(["count"], [(count,)])
        if "GROUP BY district" in query:
            return FakeQueryResult(
                ["key", "event_count", "death_count", "injury_count", "arrest_count", "affected_count"],
                [("Dhaka", 1, 1, 2, 0, 0)],
            )
        return FakeQueryResult(
            ["event_count", "death_count", "injury_count", "arrest_count", "affected_count"],
            [(1, 1, 2, 0, 0)],
        )

    def insert(self, table: str, data: list[tuple], column_names: list[str]):
        self.inserts.append((table, data, column_names))


def _event(db_session) -> NewsEvent:
    article = Article(title="Crash", body="Crash report.", source="Daily", content_hash="hash")
    db_session.add(article)
    db_session.flush()
    event = NewsEvent(
        article_id=article.id,
        event_type="road_accident",
        event_subtype=None,
        event_date=date(2026, 5, 1),
        district="Dhaka",
        death_count=1,
        injury_count=2,
        confidence=0.9,
    )
    db_session.add(event)
    db_session.flush()
    return event


def test_clickhouse_sync_creates_table_and_inserts_event(db_session) -> None:
    event = _event(db_session)
    client = FakeClickHouseClient()

    synced = EventAnalyticsSyncService(db_session, client=client, enabled=True).sync_event(event)

    assert synced is True
    assert "CREATE TABLE IF NOT EXISTS fact_news_events" in client.commands[0]
    assert client.inserts[0][0] == "fact_news_events"
    row = client.inserts[0][1][0]
    assert row[0] == event.id
    assert row[2] == "road_accident"
    assert row[5] == "Daily"


def test_clickhouse_sync_skips_duplicate_event(db_session) -> None:
    event = _event(db_session)
    client = FakeClickHouseClient(existing_ids={event.id})

    synced = EventAnalyticsSyncService(db_session, client=client, enabled=True).sync_event(event)

    assert synced is False
    assert client.inserts == []


def test_clickhouse_summary_and_bucket_queries() -> None:
    client = FakeClickHouseClient()
    service = ClickHouseAnalyticsService(client=client)

    summary = service.summary(EventAnalyticsFilters(event_type="road_accident"))
    by_district = service.by_district(EventAnalyticsFilters(district="Dhaka"))

    assert summary["event_count"] == 1
    assert by_district[0]["key"] == "Dhaka"
    assert "{event_type:String}" in client.queries[0][0]
    assert client.queries[0][1] == {"event_type": "road_accident"}


def test_analytics_factory_falls_back_to_postgres(monkeypatch, db_session) -> None:
    _event(db_session)

    class FailingClickHouseAnalyticsService:
        def summary(self, filters):
            raise RuntimeError("clickhouse unavailable")

    monkeypatch.setattr(
        factory,
        "get_settings",
        lambda: SimpleNamespace(analytics_backend="clickhouse"),
    )
    monkeypatch.setattr(factory, "ClickHouseAnalyticsService", FailingClickHouseAnalyticsService)

    summary = factory.AnalyticsService(db_session).summary(EventAnalyticsFilters())

    assert summary["event_count"] == 1
    assert summary["death_count"] == 1
