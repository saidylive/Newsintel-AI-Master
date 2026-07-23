from app.services.classification.keyword_prefilter import KeywordPrefilterService


def test_prefilter_uses_tags_and_section() -> None:
    result = KeywordPrefilterService().classify(
        title="চাঁদপুরের খবর",
        body="এটি সাধারণ প্রতিবেদন।",
        section="জেলা",
        tags=["পুলিশ", "মামলা", "গ্রেপ্তার"],
    )

    assert result.is_relevant
    assert result.candidate_event_types[0] == "crime"
