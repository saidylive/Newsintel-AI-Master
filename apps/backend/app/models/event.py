from datetime import date, datetime
from decimal import Decimal

from typing import Any

from sqlalchemy import Date, DateTime, ForeignKey, Index, Integer, Numeric, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.models.types import BigIntPrimaryKey, JSONBType


class NewsEvent(Base):
    __tablename__ = "news_events"
    __table_args__ = (
        # Covers the common (event_type, district) filter pair in /events list
        Index("ix_news_events_type_district", "event_type", "district"),
    )

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    # Natural key for teacher-pipeline incidents (one row per clustered incident).
    # Unique when present; NULL for backend-extracted, article-level events.
    incident_id: Mapped[str | None] = mapped_column(Text, unique=True, index=True)
    # An incident aggregates many articles, so it owns no single article.
    article_id: Mapped[int | None] = mapped_column(ForeignKey("articles.id"), nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    event_subtype: Mapped[str | None] = mapped_column(Text)
    event_date: Mapped[date | None] = mapped_column(Date, index=True)
    event_date_confidence: Mapped[Decimal | None] = mapped_column(Numeric)
    country: Mapped[str | None] = mapped_column(Text)
    division: Mapped[str | None] = mapped_column(Text, index=True)
    district: Mapped[str | None] = mapped_column(Text, index=True)
    upazila: Mapped[str | None] = mapped_column(Text)
    location_text: Mapped[str | None] = mapped_column(Text)
    latitude: Mapped[Decimal | None] = mapped_column(Numeric)
    longitude: Mapped[Decimal | None] = mapped_column(Numeric)
    death_count: Mapped[int | None] = mapped_column(Integer)
    injury_count: Mapped[int | None] = mapped_column(Integer)
    arrest_count: Mapped[int | None] = mapped_column(Integer)
    affected_count: Mapped[int | None] = mapped_column(Integer)
    victim_count: Mapped[int | None] = mapped_column(Integer)
    suspect_count: Mapped[int | None] = mapped_column(Integer)
    vehicle_count: Mapped[int | None] = mapped_column(Integer)
    money_amount: Mapped[Decimal | None] = mapped_column(Numeric)
    summary: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric)
    extraction_model: Mapped[str | None] = mapped_column(Text)
    # Incident-level provenance from the promotion payload (NULL for article events).
    member_count: Mapped[int | None] = mapped_column(Integer)
    geonames_id: Mapped[int | None] = mapped_column(Integer)
    source_publishers: Mapped[Any | None] = mapped_column(JSONBType)
    members: Mapped[Any | None] = mapped_column(JSONBType)
    metrics: Mapped[Any | None] = mapped_column(JSONBType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    article = relationship("Article", back_populates="events")
    entities = relationship("EventEntity", back_populates="event", cascade="all, delete-orphan")
    evidence = relationship("EventEvidence", back_populates="event", cascade="all, delete-orphan")


class EventEntity(Base):
    __tablename__ = "event_entities"

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("news_events.id"), nullable=False, index=True)
    article_id: Mapped[int | None] = mapped_column(ForeignKey("articles.id"), nullable=True, index=True)
    entity_type: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    entity_name: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_name: Mapped[str | None] = mapped_column(Text)
    role: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    event = relationship("NewsEvent", back_populates="entities")


class EventEvidence(Base):
    __tablename__ = "event_evidence"

    id: Mapped[int] = mapped_column(BigIntPrimaryKey, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("news_events.id"), nullable=False, index=True)
    article_id: Mapped[int | None] = mapped_column(ForeignKey("articles.id"), nullable=True, index=True)
    field_name: Mapped[str | None] = mapped_column(Text)
    extracted_value: Mapped[str | None] = mapped_column(Text)
    evidence_sentence: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    event = relationship("NewsEvent", back_populates="evidence")
