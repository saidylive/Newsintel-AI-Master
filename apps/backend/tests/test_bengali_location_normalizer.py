from app.services.location.bangladesh_location_normalizer import normalize_bangladesh_location


def test_bengali_location_normalizer_bengali_alias() -> None:
    result = normalize_bangladesh_location("গাজীপুরের কালিয়াকৈরে দুর্ঘটনা")

    assert result["country"] == "Bangladesh"
    assert result["division"] == "Dhaka"
    assert result["district"] == "Gazipur"
    assert result["district_bn"] == "গাজীপুর"


def test_bengali_location_normalizer_english_alias() -> None:
    result = normalize_bangladesh_location("near Chittagong port")

    assert result["division"] == "Chattogram"
    assert result["district"] == "Chattogram"


def test_bengali_location_normalizer_unknown() -> None:
    result = normalize_bangladesh_location("অজানা এলাকা")

    assert result["country"] == "Bangladesh"
    assert result["district"] is None
