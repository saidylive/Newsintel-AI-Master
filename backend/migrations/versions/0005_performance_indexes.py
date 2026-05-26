"""Add performance indexes on articles and news_events.

- articles: source, published_at, external_id, language, (source, published_at) compound
- articles: GIN trigram index on title for ILIKE search
- news_events: (event_type, district) compound

Revision ID: 0005
Revises: 0004
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005_performance_indexes"
down_revision = "0004_article_pipeline_logs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Enable pg_trgm for trigram-based ILIKE on article titles
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    # articles — filter/sort columns used heavily in list_articles endpoint
    op.create_index("ix_articles_source", "articles", ["source"])
    op.create_index("ix_articles_published_at", "articles", ["published_at"])
    op.create_index("ix_articles_language", "articles", ["language"])
    # external_id used by seed scripts to map article rows (full-table scan without this)
    op.create_index("ix_articles_external_id", "articles", ["external_id"])
    # Compound covers "filter by source within date range" in one index scan
    op.create_index("ix_articles_source_published_at", "articles", ["source", "published_at"])
    # GIN trigram — enables fast ILIKE '%q%' on title
    op.create_index(
        "ix_articles_title_trgm",
        "articles",
        ["title"],
        postgresql_using="gin",
        postgresql_ops={"title": "gin_trgm_ops"},
    )

    # news_events — covers the common (event_type, district) filter pair in /events
    op.create_index("ix_news_events_type_district", "news_events", ["event_type", "district"])


def downgrade() -> None:
    op.drop_index("ix_news_events_type_district", table_name="news_events")
    op.drop_index("ix_articles_title_trgm", table_name="articles")
    op.drop_index("ix_articles_source_published_at", table_name="articles")
    op.drop_index("ix_articles_external_id", table_name="articles")
    op.drop_index("ix_articles_language", table_name="articles")
    op.drop_index("ix_articles_published_at", table_name="articles")
    op.drop_index("ix_articles_source", table_name="articles")
