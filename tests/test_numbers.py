from newsintel_nlp.numbers import BanglaNumberNormalizer


def test_bangla_digit_conversion() -> None:
    normalizer = BanglaNumberNormalizer()

    assert normalizer.normalize_digits("০১২৩৪৫৬৭৮৯") == "0123456789"


def test_lakh_money_normalization() -> None:
    normalizer = BanglaNumberNormalizer()

    assert normalizer.normalize_number_expressions("৫ লাখ টাকা") == "500000 টাকা"
    assert normalizer.normalize_number_expressions("২.৫ লাখ") == "250000"


def test_numeric_mention_extraction() -> None:
    normalizer = BanglaNumberNormalizer()

    mentions = normalizer.extract_numeric_mentions("বাসচাপায় ৩ জন নিহত ও ৫ লাখ টাকা ক্ষতি।")

    assert [mention.normalized_value for mention in mentions] == [3, 500000]
    assert mentions[0].unit == "জন"
    assert mentions[1].unit == "টাকা"
    assert "নিহত" in mentions[0].context
