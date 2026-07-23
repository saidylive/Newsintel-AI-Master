from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.types import BigIntPrimaryKey, JSONBType


class ArticlePipelineLog(Base):
    """One row per article. Upserted after every pipeline run.

    status values: filtered | no_event | done | error
    last_stage values: prefilter | pass1 | pass2 | persist
    """
    __tablename__ = "article_pipeline_logs"
    __table_args__ = (UniqueConstraint("article_id", name="uq_pipeline_log_article"),)

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    last_stage: Mapped[str | None] = mapped_column(Text)
    prefilter_types: Mapped[list[str] | None] = mapped_column(JSONBType)
    pass1_event_types: Mapped[list[str] | None] = mapped_column(JSONBType)
    events_saved: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    processing_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    article = relationship("Article", backref="pipeline_log")
