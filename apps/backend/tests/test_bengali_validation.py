from app.services.extraction.validation import EventValidationService


def _raw_event(metrics: dict, event_date=None) -> dict:
    return {
        "article_id": "1",
        "has_event": True,
        "events": [
            {
                "event_type": "road_accident",
                "event_subtype": None,
                "event_date": event_date,
                "location": {
                    "country": "Bangladesh",
                    "division": None,
                    "district": "Dhaka",
                    "upazila": None,
                    "location_text": "ঢাকা",
                },
                "metrics": {
                    "death_count": metrics.get("death_count"),
                    "injury_count": metrics.get("injury_count"),
                    "arrest_count": metrics.get("arrest_count"),
                    "affected_count": None,
                    "victim_count": None,
                    "suspect_count": None,
                    "vehicle_count": metrics.get("vehicle_count", 1),
                    "money_amount": None,
                },
                "entities": {
                    "persons": [],
                    "organizations": [],
                    "locations": ["ঢাকা"],
                    "vehicles": [],
                    "weapons": [],
                },
                "summary": "দুর্ঘটনায় হতাহতের ঘটনা।",
                "evidence_sentences": ["আজ ঢাকায় দুর্ঘটনায় ৩ জন নিহত।"],
                "confidence": 0.8,
            }
        ],
        "rejection_reason": None,
    }


def test_validation_warns_when_bengali_regex_metric_missing() -> None:
    result = EventValidationService().validate_raw(
        _raw_event({"death_count": None}),
        article_text="আজ ঢাকায় দুর্ঘটনায় ৩ জন নিহত।",
        published_at="2026-05-16T10:00:00+06:00",
    )

    assert result.status == "needs_review"
    assert any("death_count missing" in warning for warning in result.warnings)


def test_validation_marks_needs_review_when_bengali_metric_conflicts() -> None:
    result = EventValidationService().validate_raw(
        _raw_event({"death_count": 2}),
        article_text="আজ ঢাকায় দুর্ঘটনায় ৩ জন নিহত।",
        published_at="2026-05-16T10:00:00+06:00",
    )

    assert result.status == "needs_review"
    assert any("conflicts with regex value 3" in reason for reason in result.errors)


def test_validation_fills_bengali_relative_date() -> None:
    result = EventValidationService().validate_raw(
        _raw_event({"death_count": 3}),
        article_text="গতকাল ঢাকায় দুর্ঘটনায় ৩ জন নিহত।",
        published_at="2026-05-16T10:00:00+06:00",
    )

    assert result.result is not None
    assert result.result.events[0].event_date == "2026-05-15"
