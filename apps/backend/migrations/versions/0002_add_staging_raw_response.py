"""add staging raw response

Revision ID: 0002_add_staging_raw_response
Revises: 0001_extracted_events_core
Create Date: 2026-05-16
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_add_staging_raw_response"
down_revision = "0001_extracted_events_core"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "extracted_event_staging",
        sa.Column("raw_response", postgresql.JSONB(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("extracted_event_staging", "raw_response")
