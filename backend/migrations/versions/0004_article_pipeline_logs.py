"""article pipeline logs

Revision ID: 0004_article_pipeline_logs
Revises: 0003_article_jsonl_metadata
Create Date: 2026-05-26
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_article_pipeline_logs"
down_revision = "0003_article_jsonl_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "article_pipeline_logs",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("article_id", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("last_stage", sa.Text(), nullable=True),
        sa.Column("prefilter_types", postgresql.JSONB(), nullable=True),
        sa.Column("pass1_event_types", postgresql.JSONB(), nullable=True),
        sa.Column("events_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("processing_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["article_id"], ["articles.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("article_id", name="uq_pipeline_log_article"),
    )
    op.create_index("ix_article_pipeline_logs_article_id", "article_pipeline_logs", ["article_id"])
    op.create_index("ix_article_pipeline_logs_status", "article_pipeline_logs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_article_pipeline_logs_status", table_name="article_pipeline_logs")
    op.drop_index("ix_article_pipeline_logs_article_id", table_name="article_pipeline_logs")
    op.drop_table("article_pipeline_logs")
