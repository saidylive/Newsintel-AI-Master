from app.services.classification.keyword_prefilter import KeywordPrefilterService


def test_prefilter_detects_english_road_accident() -> None:
    result = KeywordPrefilterService().classify("Bus crash", "Two injured on the highway.")

    assert result.is_relevant
    assert result.candidate_event_types[0] == "road_accident"


def test_prefilter_detects_bangla_crime() -> None:
    result = KeywordPrefilterService().classify(None, "পুলিশ হত্যা মামলায় একজনকে গ্রেপ্তার করেছে।")

    assert result.is_relevant
    assert result.candidate_event_types[0] == "crime"


def test_prefilter_marks_irrelevant() -> None:
    result = KeywordPrefilterService().classify("Sports update", "The team won the match.")

    assert not result.is_relevant
