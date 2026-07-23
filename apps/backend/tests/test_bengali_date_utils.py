from datetime import date

from app.services.bengali.date_utils import resolve_bengali_relative_date


def test_bengali_relative_date_today() -> None:
    assert resolve_bengali_relative_date("আজ দুর্ঘটনা ঘটেছে", date(2026, 5, 16)) == "2026-05-16"


def test_bengali_relative_date_yesterday() -> None:
    assert resolve_bengali_relative_date("গতকাল আগুন লাগে", "2026-05-16T09:00:00+06:00") == "2026-05-15"


def test_bengali_relative_date_day_before_yesterday() -> None:
    assert resolve_bengali_relative_date("পরশু মামলা হয়েছে", date(2026, 5, 16)) == "2026-05-14"
