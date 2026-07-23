from datetime import date
from decimal import Decimal
import logging

from sqlalchemy.orm import Session

from app.models import EventEntity, EventEvidence, EventExtractionJob, ExtractedEventStaging, NewsEvent
from app.schemas.extraction import ArticleEventExtractionResult, ExtractedEvent
from app.services.analytics.clickhouse import EventAnalyticsSyncService

logger = logging.getLogger(__name__)


class EventPromotionService:
    def __init__(self, db: Session):
        self.db = db

    def promote_staging(
        self, staging: ExtractedEventStaging, job: EventExtractionJob | None = None
    ) -> list[NewsEvent]:
        if staging.validation_status != "valid":
            raise ValueError("Only valid staging outputs can be promoted")

        result = ArticleEventExtractionResult.model_validate(staging.raw_output)
        if not result.has_event:
            if job:
                job.status = "skipped"
            self.db.flush()
            return []

        promoted: list[NewsEvent] = []
        for extracted in result.events:
            if not self._is_auto_promotable(extracted):
                if job:
                    job.status = "needs_review"
                staging.validation_status = "needs_review"
                continue

            event = self._create_event(staging, extracted)
            self.db.add(event)
            self.db.flush()
            self._create_entities(event, extracted)
            self._create_evidence(event, extracted)
            promoted.append(event)
            self._sync_to_clickhouse(event)

        if job:
            job.status = "completed" if promoted else "needs_review"
        self.db.flush()
        return promoted

    def _create_event(self, staging: ExtractedEventStaging, extracted: ExtractedEvent) -> NewsEvent:
        metrics = extracted.metrics
        location = extracted.location
        return NewsEvent(
            article_id=staging.article_id,
            event_type=str(extracted.event_type),
            event_subtype=extracted.event_subtype,
            event_date=self._parse_date(extracted.event_date),
            event_date_confidence=None,
            country=location.country,
            division=location.division,
            district=location.district,
            upazila=location.upazila,
            location_text=location.location_text,
            death_count=metrics.death_count,
            injury_count=metrics.injury_count,
            arrest_count=metrics.arrest_count,
            affected_count=metrics.affected_count,
            victim_count=metrics.victim_count,
            suspect_count=metrics.suspect_count,
            vehicle_count=metrics.vehicle_count,
            money_amount=self._decimal(metrics.money_amount),
            summary=extracted.summary,
            confidence=self._decimal(extracted.confidence),
            extraction_model=staging.model_name,
        )

    def _create_entities(self, event: NewsEvent, extracted: ExtractedEvent) -> None:
        entity_groups = {
            "person": extracted.entities.persons,
            "organization": extracted.entities.organizations,
            "location": extracted.entities.locations,
            "vehicle": extracted.entities.vehicles,
            "weapon": extracted.entities.weapons,
        }
        for entity_type, names in entity_groups.items():
            for name in names:
                self.db.add(
                    EventEntity(
                        event_id=event.id,
                        article_id=event.article_id,
                        entity_type=entity_type,
                        entity_name=name,
                        normalized_name=name.lower(),
                        confidence=event.confidence,
                    )
                )

    def _create_evidence(self, event: NewsEvent, extracted: ExtractedEvent) -> None:
        for sentence in extracted.evidence_sentences:
            self.db.add(
                EventEvidence(
                    event_id=event.id,
                    article_id=event.article_id,
                    field_name="event",
                    extracted_value=extracted.summary,
                    evidence_sentence=sentence,
                    confidence=event.confidence,
                )
            )

    def _sync_to_clickhouse(self, event: NewsEvent) -> None:
        try:
            EventAnalyticsSyncService(self.db).sync_event(event)
        except Exception:
            logger.exception(
                "Failed to sync promoted event to ClickHouse",
                extra={"event_id": event.id},
            )

    @staticmethod
    def _is_auto_promotable(event: ExtractedEvent) -> bool:
        return (
            event.confidence >= 0.5
            and event.event_type != "unknown"
            and bool(event.location.location_text or event.location.district)
        )

    @staticmethod
    def _parse_date(value: str | None) -> date | None:
        if not value:
            return None
        return date.fromisoformat(value)

    @staticmethod
    def _decimal(value: float | int | None) -> Decimal | None:
        if value is None:
            return None
        return Decimal(str(value))
