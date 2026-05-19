from newsintel_nlp.cleaning import BanglaTextCleaner


def test_html_cleaning_and_digit_normalization() -> None:
    cleaner = BanglaTextCleaner()
    article = cleaner.clean_article(
        {
            "id": "1",
            "title": "<b>ঢাকায় ৩ জন আহত</b>",
            "section": "জেলা",
            "tags": ["ঢাকা", "আহত"],
            "body": "<p>বিজ্ঞাপন</p> বিস্তারিত পড়ুন। https://example.com ৫ জন আহত।",
        }
    )

    assert article.title.endswith("3 জন আহত")
    assert "https://example.com" not in article.body
    assert "বিজ্ঞাপন" not in article.body
    assert article.original_body.startswith("<p>")
