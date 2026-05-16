from dataclasses import dataclass


@dataclass(frozen=True)
class BangladeshLocation:
    district: str
    district_bn: str
    division: str
    division_bn: str
    aliases: tuple[str, ...]


SEED_LOCATIONS: tuple[BangladeshLocation, ...] = (
    BangladeshLocation("Dhaka", "ঢাকা", "Dhaka", "ঢাকা", ("dhaka", "ঢাকা")),
    BangladeshLocation("Gazipur", "গাজীপুর", "Dhaka", "ঢাকা", ("gazipur", "গাজীপুর")),
    BangladeshLocation("Narayanganj", "নারায়ণগঞ্জ", "Dhaka", "ঢাকা", ("narayanganj", "নারায়ণগঞ্জ", "নারায়ণগঞ্জ")),
    BangladeshLocation("Chattogram", "চট্টগ্রাম", "Chattogram", "চট্টগ্রাম", ("chattogram", "chittagong", "চট্টগ্রাম")),
    BangladeshLocation("Cumilla", "কুমিল্লা", "Chattogram", "চট্টগ্রাম", ("cumilla", "comilla", "কুমিল্লা")),
    BangladeshLocation("Sylhet", "সিলেট", "Sylhet", "সিলেট", ("sylhet", "সিলেট")),
    BangladeshLocation("Rajshahi", "রাজশাহী", "Rajshahi", "রাজশাহী", ("rajshahi", "রাজশাহী")),
    BangladeshLocation("Khulna", "খুলনা", "Khulna", "খুলনা", ("khulna", "খুলনা")),
    BangladeshLocation("Barishal", "বরিশাল", "Barishal", "বরিশাল", ("barishal", "barisal", "বরিশাল")),
    BangladeshLocation("Rangpur", "রংপুর", "Rangpur", "রংপুর", ("rangpur", "রংপুর")),
)


def normalize_bangladesh_location(location_text: str | None) -> dict[str, str | None]:
    if not location_text:
        return _empty(location_text)

    text = str(location_text).casefold()
    for item in SEED_LOCATIONS:
        if any(alias.casefold() in text for alias in item.aliases):
            return {
                "country": "Bangladesh",
                "country_bn": "বাংলাদেশ",
                "division": item.division,
                "division_bn": item.division_bn,
                "district": item.district,
                "district_bn": item.district_bn,
                "matched_text": str(location_text),
            }
    return _empty(location_text)


def _empty(location_text: str | None) -> dict[str, str | None]:
    return {
        "country": "Bangladesh",
        "country_bn": "বাংলাদেশ",
        "division": None,
        "division_bn": None,
        "district": None,
        "district_bn": None,
        "matched_text": location_text,
    }
