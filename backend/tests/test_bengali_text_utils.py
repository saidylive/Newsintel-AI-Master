from app.services.bengali.text_utils import (
    clean_bengali_text,
    normalize_bengali_digits,
    replace_bengali_number_words,
)


def test_bengali_digit_normalization() -> None:
    assert normalize_bengali_digits("৩ জন নিহত, ১২ জন আহত") == "3 জন নিহত, 12 জন আহত"


def test_bengali_number_word_conversion() -> None:
    assert replace_bengali_number_words("তিনজন নিহত এবং পাঁচ জন আহত") == "3 জন নিহত এবং 5 জন আহত"


def test_clean_bengali_text_normalizes_digits_words_and_space() -> None:
    assert clean_bengali_text("  তিনজন   নিহত  ") == "3 জন নিহত"
