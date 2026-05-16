from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.schemas.extraction import ArticleEventExtractionResult, ExtractedEvent
from app.services.bengali.date_utils import resolve_bengali_relative_date
from app.services.bengali.metric_utils import extract_bengali_metrics


@dataclass(frozen=True)
class ValidationResult:
    status: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    result: ArticleEventExtractionResult | None = None


class EventValidationService:
    def validate_raw(
        self,
        raw_output: dict,
        article_text: str | None = None,
        published_at: Any = None,
    ) -> ValidationResult:
        try:
            result = ArticleEventExtractionResult.model_validate(raw_output)
        except ValidationError as exc:
            return ValidationResult("invalid", [error["msg"] for error in exc.errors()])

        errors: list[str] = []
        review_reasons: list[str] = []
        warnings: list[str] = []

        if not result.has_event:
            return ValidationResult("valid", result=result)

        bengali_metrics = extract_bengali_metrics(article_text) if article_text else {}
        resolved_date = resolve_bengali_relative_date(article_text, published_at) if article_text else None

        for index, event in enumerate(result.events):
            event_errors, event_review = self._validate_event(event)
            errors.extend([f"events[{index}]: {message}" for message in event_errors])
            review_reasons.extend([f"events[{index}]: {message}" for message in event_review])
            metric_warnings, metric_reviews = self._compare_bengali_metrics(index, event, bengali_metrics)
            warnings.extend(metric_warnings)
            review_reasons.extend(metric_reviews)
            if not event.event_date and resolved_date:
                event.event_date = resolved_date
                warnings.append(
                    f"events[{index}]: event_date filled from Bengali relative date with low confidence"
                )

        if errors:
            return ValidationResult("invalid", errors, warnings, result)
        if review_reasons or warnings:
            return ValidationResult("needs_review", review_reasons, warnings, result)
        return ValidationResult("valid", warnings=warnings, result=result)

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

    @staticmethod
    def _compare_bengali_metrics(
        index: int, event: ExtractedEvent, regex_metrics: dict[str, int]
    ) -> tuple[list[str], list[str]]:
        warnings: list[str] = []
        review: list[str] = []
        if not regex_metrics:
            return warnings, review

        for metric_name, regex_value in regex_metrics.items():
            llm_value = getattr(event.metrics, metric_name)
            label = f"events[{index}]: {metric_name}"
            if llm_value is None:
                warnings.append(f"{label} missing; regex found {regex_value}")
            elif int(llm_value) != int(regex_value):
                review.append(f"{label} conflicts with regex value {regex_value}")
        return warnings, review
