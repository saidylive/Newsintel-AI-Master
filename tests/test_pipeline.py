from newsintel_nlp.pipeline import BanglaNewsPreExtractionPipeline
from newsintel_nlp.validation import NumericEventValidator


def test_extraction_should_run_false_when_no_number() -> None:
    result = BanglaNewsPreExtractionPipeline().run(
        {
            "id": "a1",
            "title": "ঢাকায় দুর্ঘটনা",
            "body": "ঢাকায় একটি দুর্ঘটনা ঘটেছে।",
        }
    )

    assert result.numeric_relevance.extraction_should_run is False
    assert result.numeric_relevance.rejection_reason == "No explicit numeric value found."
    assert result.ollama_payload["should_send"] is False


def test_extraction_should_run_true_for_accident_with_numeric_deaths() -> None:
    result = BanglaNewsPreExtractionPipeline().run(
        {
            "id": "a2",
            "title": "বাসচাপায় ৩ জন নিহত",
            "section": "জেলা",
            "tags": ["সড়ক দুর্ঘটনা"],
            "body": "ঢাকায় বাসচাপায় ৩ জন নিহত ও ৫ জন আহত হয়েছেন।",
        }
    )

    assert result.numeric_relevance.extraction_should_run is True
    assert result.event_type is not None
    assert result.event_type.label == "road_accident"
    assert result.ollama_payload["should_send"] is True
    assert len(result.ollama_payload["numeric_mentions"]) >= 2


def test_validator_removes_events_without_numeric_values() -> None:
    validator = NumericEventValidator()

    result = validator.validate(
        {
            "has_event": True,
            "events": [
                {"event_type": "crime", "values": []},
                {"event_type": "road_accident", "values": [{"normalized_value": 3, "unit": "জন"}]},
            ],
        }
    )

    assert result["has_event"] is True
    assert len(result["events"]) == 1
    assert result["events"][0]["event_type"] == "road_accident"


def test_validator_returns_no_event_when_no_numeric_events_remain() -> None:
    validator = NumericEventValidator()

    result = validator.validate({"has_event": True, "events": [{"event_type": "crime", "values": []}]})

    assert result == {
        "has_event": False,
        "events": [],
        "rejection_reason": "No explicit numeric event value found after validation.",
    }
