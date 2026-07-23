from app.services.classification.keyword_prefilter import KeywordPrefilterService


def test_bengali_road_accident_prefilter() -> None:
    result = KeywordPrefilterService().classify(
        "সড়ক দুর্ঘটনা",
        "বাস ও ট্রাকের সংঘর্ষে ৩ জন নিহত এবং ৫ জন আহত হয়েছেন।",
    )

    assert result.is_relevant
    assert result.candidate_event_types[0] == "road_accident"


def test_bengali_fire_disaster_prefilter() -> None:
    result = KeywordPrefilterService().classify(None, "অগ্নিকাণ্ডে পাঁচজন দগ্ধ, ফায়ার সার্ভিস ঘটনাস্থলে।")

    assert result.is_relevant
    assert result.candidate_event_types[0] == "fire_disaster"
