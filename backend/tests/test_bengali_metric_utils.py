from app.services.bengali.metric_utils import extract_bengali_metrics


def test_extract_bengali_death_patterns() -> None:
    assert extract_bengali_metrics("৩ জন নিহত")["death_count"] == 3
    assert extract_bengali_metrics("তিনজন নিহত")["death_count"] == 3
    assert extract_bengali_metrics("নিহত ৩ জন")["death_count"] == 3
    assert extract_bengali_metrics("৩ জনের মৃত্যু")["death_count"] == 3


def test_extract_bengali_injury_patterns() -> None:
    assert extract_bengali_metrics("৫ জন আহত")["injury_count"] == 5
    assert extract_bengali_metrics("আহত ৫ জন")["injury_count"] == 5
    assert extract_bengali_metrics("দগ্ধ ৫ জন")["injury_count"] == 5


def test_extract_bengali_arrest_patterns() -> None:
    assert extract_bengali_metrics("২ জন গ্রেপ্তার")["arrest_count"] == 2
    assert extract_bengali_metrics("গ্রেপ্তার ২ জন")["arrest_count"] == 2
    assert extract_bengali_metrics("আটক ২ জন")["arrest_count"] == 2
