"""article jsonl metadata

Revision ID: 0003_article_jsonl_metadata
Revises: 0002_add_staging_raw_response
Create Date: 2026-05-16
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0003_article_jsonl_metadata"
down_revision = "0002_add_staging_raw_response"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("articles", sa.Column("source_type", sa.Text(), server_default="csv", nullable=True))
    op.add_column("articles", sa.Column("section", sa.Text(), nullable=True))
    op.add_column("articles", sa.Column("author", sa.Text(), nullable=True))
    op.add_column("articles", sa.Column("tags", postgresql.JSONB(), nullable=True))
    op.add_column("articles", sa.Column("published_text", sa.Text(), nullable=True))
    op.add_column("articles", sa.Column("word_count", sa.Integer(), nullable=True))
    op.add_column("articles", sa.Column("raw_payload", postgresql.JSONB(), nullable=True))
    op.add_column(
        "articles",
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.alter_column("articles", "language", server_default="bn")


def downgrade() -> None:
    op.alter_column("articles", "language", server_default=None)
    op.drop_column("articles", "updated_at")
    op.drop_column("articles", "raw_payload")
    op.drop_column("articles", "word_count")
    op.drop_column("articles", "published_text")
    op.drop_column("articles", "tags")
    op.drop_column("articles", "author")
    op.drop_column("articles", "section")
    op.drop_column("articles", "source_type")
