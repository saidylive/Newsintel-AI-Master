from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, Text, func
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.types import BigIntPrimaryKey, JSONBType


class Article(Base):
    __tablename__ = "articles"
    __table_args__ = (
        # Compound index covers "source + date range" filter in one scan
        Index("ix_articles_source_published_at", "source", "published_at"),
        # GIN trigram for ILIKE '%q%' on title (requires pg_trgm extension)
        Index("ix_articles_title_trgm", "title", postgresql_using="gin",
              postgresql_ops={"title": "gin_trgm_ops"}),
    )

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    external_id: Mapped[str | None] = mapped_column(Text, index=True)
    source: Mapped[str | None] = mapped_column(Text, index=True)
    source_type: Mapped[str | None] = mapped_column(Text, default="csv", server_default="csv")
    title: Mapped[str | None] = mapped_column(Text)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str | None] = mapped_column(Text)
    section: Mapped[str | None] = mapped_column(Text)
    author: Mapped[str | None] = mapped_column(Text)
    tags: Mapped[list[str] | None] = mapped_column(JSONBType)
    language: Mapped[str | None] = mapped_column(Text, default="bn", server_default="bn", index=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    published_text: Mapped[str | None] = mapped_column(Text)
    word_count: Mapped[int | None] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    raw_payload: Mapped[dict | None] = mapped_column(JSONBType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    jobs = relationship("EventExtractionJob", back_populates="article")
    staging_outputs = relationship("ExtractedEventStaging", back_populates="article")
    events = relationship("NewsEvent", back_populates="article")
