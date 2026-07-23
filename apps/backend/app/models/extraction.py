from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, ForeignKey, Integer, Numeric, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.types import BigIntPrimaryKey, JSONBType


class EventExtractionJob(Base):
    __tablename__ = "event_extraction_jobs"

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(Text, default="pending", server_default="pending", nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    model_name: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    article = relationship("Article", back_populates="jobs")


class ExtractedEventStaging(Base):
    __tablename__ = "extracted_event_staging"

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), nullable=False, index=True)
    raw_output: Mapped[dict] = mapped_column(JSONBType, nullable=False)
    raw_response: Mapped[dict | None] = mapped_column(JSONBType)
    validation_status: Mapped[str] = mapped_column(
        Text, default="pending", server_default="pending", nullable=False
    )
    validation_errors: Mapped[dict | None] = mapped_column(JSONBType)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric)
    model_name: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    article = relationship("Article", back_populates="staging_outputs")
