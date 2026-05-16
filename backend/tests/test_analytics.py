from datetime import date

from app.models import Article, NewsEvent
from app.services.analytics.postgres_analytics import EventAnalyticsFilters, PostgresAnalyticsService


def test_postgres_analytics_summary_and_buckets(db_session) -> None:
    article = Article(title="Crash", body="Crash report.", source="Daily", content_hash="hash")
    db_session.add(article)
    db_session.flush()
    db_session.add_all(
        [
            NewsEvent(
                article_id=article.id,
                event_type="road_accident",
                event_date=date(2026, 5, 1),
                district="Dhaka",
                death_count=1,
                injury_count=2,
            ),
            NewsEvent(
                article_id=article.id,
                event_type="crime",
                event_date=date(2026, 5, 2),
                district="Gazipur",
                arrest_count=3,
            ),
        ]
    )
    db_session.commit()

    service = PostgresAnalyticsService(db_session)
    summary = service.summary(EventAnalyticsFilters())
    by_type = service.by_event_type(EventAnalyticsFilters())

    assert summary["event_count"] == 2
    assert summary["death_count"] == 1
    assert {row["key"] for row in by_type} == {"crime", "road_accident"}
