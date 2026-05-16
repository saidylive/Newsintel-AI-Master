from dataclasses import dataclass

from app.services.bengali.text_utils import clean_bengali_text


@dataclass(frozen=True)
class PrefilterResult:
    candidate_event_types: list[str]
    confidence: float
    is_relevant: bool


class KeywordPrefilterService:
    keywords: dict[str, tuple[str, ...]] = {
        "road_accident": (
            "accident",
            "crash",
            "collision",
            "bus",
            "truck",
            "motorcycle",
            "road",
            "highway",
            "সড়ক দুর্ঘটনা",
            "দুর্ঘটনা",
            "বাস",
            "ট্রাক",
            "মোটরসাইকেল",
            "চাপা",
            "সংঘর্ষ",
            "মহাসড়ক",
            "নিহত",
            "আহত",
        ),
        "crime": (
            "murder",
            "killed",
            "arrested",
            "robbery",
            "theft",
            "police",
            "suspect",
            "crime",
            "হত্যা",
            "খুন",
            "লাশ উদ্ধার",
            "ধর্ষণ",
            "অপহরণ",
            "গ্রেপ্তার",
            "আটক",
            "ডাকাতি",
            "চুরি",
            "ছিনতাই",
            "মাদক",
            "পুলিশ",
            "র‌্যাব",
            "অপরাধ",
            "আসামি",
            "মামলা",
            "অস্ত্র",
            "গুলি",
        ),
        "fire_disaster": (
            "fire",
            "burned",
            "blaze",
            "explosion",
            "factory fire",
            "আগুন",
            "অগ্নিকাণ্ড",
            "দগ্ধ",
            "বিস্ফোরণ",
            "পুড়ে",
            "ফায়ার সার্ভিস",
            "ভবন ধস",
            "বন্যা",
            "ঘূর্ণিঝড়",
            "ঝড়",
        ),
    }

    def classify(
        self,
        title: str | None,
        body: str,
        section: str | None = None,
        tags: list[str] | str | None = None,
    ) -> PrefilterResult:
        tag_text = " ".join(tags) if isinstance(tags, list) else (tags or "")
        text = clean_bengali_text(f"{title or ''}\n{section or ''}\n{tag_text}\n{body}").lower()
        scores: dict[str, int] = {}
        for event_type, words in self.keywords.items():
            score = sum(1 for word in words if word.lower() in text)
            if score:
                scores[event_type] = score

        if not scores:
            return PrefilterResult([], 0.0, False)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_score = ranked[0][1]
        confidence = min(0.95, 0.45 + top_score * 0.15)
        return PrefilterResult([event_type for event_type, _ in ranked], confidence, True)
