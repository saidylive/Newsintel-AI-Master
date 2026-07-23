import re

BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

BENGALI_NUMBER_WORDS: dict[str, str] = {
    "শূন্য": "0",
    "এক": "1",
    "একজন": "1 জন",
    "দুই": "2",
    "দুজন": "2 জন",
    "দুইজন": "2 জন",
    "তিন": "3",
    "তিনজন": "3 জন",
    "চার": "4",
    "চারজন": "4 জন",
    "পাঁচ": "5",
    "পাঁচজন": "5 জন",
    "ছয়": "6",
    "ছয়": "6",
    "ছয়জন": "6 জন",
    "ছয়জন": "6 জন",
    "সাত": "7",
    "সাতজন": "7 জন",
    "আট": "8",
    "আটজন": "8 জন",
    "নয়": "9",
    "নয়": "9",
    "নয়জন": "9 জন",
    "নয়জন": "9 জন",
    "দশ": "10",
    "দশজন": "10 জন",
    "এগারো": "11",
    "বারো": "12",
    "তেরো": "13",
    "চৌদ্দ": "14",
    "পনেরো": "15",
    "ষোলো": "16",
    "সতেরো": "17",
    "আঠারো": "18",
    "উনিশ": "19",
    "বিশ": "20",
}


def normalize_bengali_digits(text: str | None) -> str:
    if not text:
        return ""
    return str(text).translate(BENGALI_DIGITS)


def replace_bengali_number_words(text: str | None) -> str:
    if not text:
        return ""

    normalized = str(text)
    for word in sorted(BENGALI_NUMBER_WORDS, key=len, reverse=True):
        value = BENGALI_NUMBER_WORDS[word]
        normalized = re.sub(rf"(?<!\S){re.escape(word)}(?!\S)", value, normalized)
    return normalized


def normalize_bengali_whitespace(text: str | None) -> str:
    if not text:
        return ""
    normalized = str(text).replace("\u200c", "").replace("\u200d", "")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def clean_bengali_text(text: str | None) -> str:
    normalized = normalize_bengali_digits(text)
    normalized = replace_bengali_number_words(normalized)
    normalized = normalize_bengali_whitespace(normalized)
    return normalized


def contains_bengali(text: str | None) -> bool:
    if not text:
        return False
    return bool(re.search(r"[\u0980-\u09FF]", str(text)))
