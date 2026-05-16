from dataclasses import dataclass, field

from pydantic import ValidationError

from app.schemas.extraction import ArticleEventExtractionResult, ExtractedEvent


@dataclass(frozen=True)
class ValidationResult:
    status: str
    errors: list[str] = field(default_factory=list)
    result: ArticleEventExtractionResult | None = None


class EventValidationService:
    def validate_raw(self, raw_output: dict) -> ValidationResult:
        try:
            result = ArticleEventExtractionResult.model_validate(raw_output)
        except ValidationError as exc:
            return ValidationResult("invalid", [error["msg"] for error in exc.errors()])

        errors: list[str] = []
        review_reasons: list[str] = []

        if not result.has_event:
            return ValidationResult("valid", result=result)

        for index, event in enumerate(result.events):
            event_errors, event_review = self._validate_event(event)
            errors.extend([f"events[{index}]: {message}" for message in event_errors])
            review_reasons.extend([f"events[{index}]: {message}" for message in event_review])

        if errors:
            return ValidationResult("invalid", errors, result)
        if review_reasons:
            return ValidationResult("needs_review", review_reasons, result)
        return ValidationResult("valid", result=result)

    def _validate_event(self, event: ExtractedEvent) -> tuple[list[str], list[str]]:
        errors: list[str] = []
        review: list[str] = []

        if event.confidence < 0.5:
            review.append("confidence below auto-promotion threshold")
        if event.event_type == "unknown":
            review.append("unknown event_type cannot be auto-promoted")
        if not (event.location.location_text or event.location.district):
            review.append("location_text or district is required for auto-promotion")
        if event.event_type == "road_accident" and not any(
            [
                event.metrics.death_count is not None,
                event.metrics.injury_count is not None,
                event.metrics.vehicle_count is not None,
            ]
        ):
            review.append("road_accident should include death, injury, or vehicle count when available")

        return errors, review
