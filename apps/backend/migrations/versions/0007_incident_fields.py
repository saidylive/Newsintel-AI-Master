"""Add incident-level fields to news_events for promotion-payload import.

The teacher pipeline's ``13_promotion_payload.parquet`` is incident-level
(clustered across articles), so a promoted incident is stored as one
``news_events`` row keyed by a unique ``incident_id``. The article-scalar
count columns stay (filled from the incident's ``numeric_values``), and the
lossless nested arrays land in JSONB columns. Because an incident aggregates
many articles rather than owning one, ``article_id`` becomes nullable on
``news_events`` and its child tables.

Revision ID: 0007_incident_fields
Revises: 0006_auth_and_settings
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from alembic import op

revision = "0007_incident_fields"
down_revision = "0006_auth_and_settings"
branch_labels = None
depends_on = None

_JSONB = JSONB().with_variant(sa.JSON(), "sqlite")


def upgrade() -> None:
    op.add_column("news_events", sa.Column("incident_id", sa.Text(), nullable=True))
    op.add_column("news_events", sa.Column("member_count", sa.Integer(), nullable=True))
    op.add_column("news_events", sa.Column("geonames_id", sa.Integer(), nullable=True))
    op.add_column("news_events", sa.Column("source_publishers", _JSONB, nullable=True))
    op.add_column("news_events", sa.Column("members", _JSONB, nullable=True))
    op.add_column("news_events", sa.Column("metrics", _JSONB, nullable=True))
    op.create_index(
        "ix_news_events_incident_id", "news_events", ["incident_id"], unique=True
    )

    # An incident is not owned by a single article; child evidence/entities from
    # the teacher pipeline aren't linked to an imported article either.
    op.alter_column("news_events", "article_id", existing_type=sa.BigInteger(), nullable=True)
    op.alter_column("event_entities", "article_id", existing_type=sa.BigInteger(), nullable=True)
    op.alter_column("event_evidence", "article_id", existing_type=sa.BigInteger(), nullable=True)


def downgrade() -> None:
    op.alter_column("event_evidence", "article_id", existing_type=sa.BigInteger(), nullable=False)
    op.alter_column("event_entities", "article_id", existing_type=sa.BigInteger(), nullable=False)
    op.alter_column("news_events", "article_id", existing_type=sa.BigInteger(), nullable=False)
    op.drop_index("ix_news_events_incident_id", table_name="news_events")
    for col in ("metrics", "members", "source_publishers", "geonames_id", "member_count", "incident_id"):
        op.drop_column("news_events", col)
