"""Per-type prototype sentences for the embedding-based prefilter signal.

Contains both English and Bengali exemplars. The multilingual model
(paraphrase-multilingual-MiniLM-L12-v2) projects both languages into a
shared embedding space, so English prototypes already match Bengali text
cross-lingually. Bengali prototypes further anchor the space on
Bangladesh-specific vocabulary (বন্যা, ঘূর্ণিঝড়, গ্রেপ্তার, …).

Add prototypes here when you find consistently-missed event articles
during prefilter tuning. Each prototype should be one short sentence
(~12–25 words) that captures the **gist** of a typical event of that
type, not the article-level framing.
"""

from __future__ import annotations

PROTOTYPES: dict[str, tuple[str, ...]] = {
    "accident": (
        # English
        "Three people were killed when a bus overturned on the Dhaka-Comilla highway.",
        "A truck collision on the highway left several passengers injured.",
        "Two were killed and five injured in a head-on collision early Monday.",
        "A train derailment near the station left dozens hurt and one dead.",
        "Industrial accident at the factory caused multiple worker injuries.",
        "A motorcycle crash on the bypass road killed the rider on the spot.",
        "Ferry capsizes in the river with many passengers feared missing.",
        "Bus plunged into a roadside ditch killing four people instantly.",
        "Hit-and-run on the highway claimed the life of a pedestrian.",
        "Mini-truck and microbus collided head-on, leaving three dead.",
        # Bengali
        "সড়ক দুর্ঘটনায় তিনজন নিহত ও পাঁচজন আহত হয়েছেন।",
        "ট্রাক-বাসের মুখোমুখি সংঘর্ষে দুজন নিহত।",
        "মোটরসাইকেল দুর্ঘটনায় চালক ঘটনাস্থলে মারা গেছেন।",
        "ট্রেন লাইনচ্যুত হয়ে বেশ কয়েকজন আহত হয়েছেন।",
        "লঞ্চ ডুবে যাওয়ায় যাত্রীরা নিখোঁজ হয়েছেন।",
    ),
    "disaster": (
        # English
        "Heavy floods stranded thousands of people across several districts.",
        "Cyclone caused widespread damage to homes and crops in coastal areas.",
        "An earthquake of magnitude five was felt across the region.",
        "Fire broke out at the slum, destroying dozens of homes.",
        "Landslide buried several houses in the hill district.",
        "A massive blaze tore through the market, gutting shops.",
        "Flash flood submerged villages and displaced families overnight.",
        "Tornado swept through the village, destroying homes and crops.",
        "Tsunami warning issued after the coastal earthquake.",
        "Storm damage estimated at fifty crore taka across the affected area.",
        # Bengali
        "বন্যায় হাজার হাজার মানুষ পানিবন্দী হয়ে পড়েছেন।",
        "ঘূর্ণিঝড়ে উপকূলীয় এলাকার বাড়িঘর ব্যাপকভাবে ক্ষতিগ্রস্ত হয়েছে।",
        "অগ্নিকাণ্ডে বাজারের বেশ কিছু দোকান পুড়ে ছাই হয়ে গেছে।",
        "ভূমিধসে পাহাড়ি জেলায় কয়েকটি বাড়ি চাপা পড়েছে।",
        "বজ্রপাতে তিনজনের মৃত্যু হয়েছে।",
    ),
    "crop_report": (
        # English
        "Aman paddy was cultivated on lakhs of hectares in the district this season.",
        "Farmers expect a yield of two tonnes per hectare of boro rice.",
        "Wheat production this year is estimated at one lakh metric tons.",
        "Jute harvest in the region exceeded last year's output.",
        "Pest attack damaged paddy fields across thousands of hectares.",
        "Crop production target for the Aman season set at five lakh tonnes.",
        "Department of agriculture reports increased rice cultivation area.",
        "Potato production this Rabi season hit a record high.",
        "Onion farmers harvested above expectations across the region.",
        "Agricultural output of mustard increased by 15 percent year-on-year.",
        # Bengali
        "এ বছর আমন ধানের আবাদ লক্ষ্যমাত্রা ছাড়িয়ে গেছে।",
        "জেলায় বোরো মৌসুমে প্রতি হেক্টরে দুই টন ফলন পাওয়া গেছে।",
        "পোকার আক্রমণে হাজার হাজার হেক্টর ধানের জমি ক্ষতিগ্রস্ত হয়েছে।",
        "কৃষকরা এবার গম উৎপাদনে রেকর্ড করেছেন।",
        "পাট চাষে কৃষকরা আশানুরূপ ফলন পেয়েছেন।",
    ),
    "crime": (
        # English
        "Police arrested three suspects in connection with the robbery.",
        "A gang of armed robbers attacked a microbus and looted cash.",
        "A man was murdered in his home by unidentified attackers.",
        "Police detained the kidnapping suspect at the bus terminal.",
        "Drug bust at the border yielded a large quantity of contraband.",
        "Robbers stormed the Ansar camp and looted firearms and bullets.",
        "Two suspects arrested for armed assault on bus passengers.",
        "Burglars broke into the house and stole valuables overnight.",
        "Highway robbers ambushed a bus and snatched cash and mobiles.",
        "A teenager was raped and killed in the village, police investigating.",
        # Bengali
        "পুলিশ তিনজন সন্দেহভাজনকে ডাকাতির ঘটনায় গ্রেপ্তার করেছে।",
        "সশস্ত্র ডাকাত দল মাইক্রোবাসে হামলা করে নগদ টাকা লুট করেছে।",
        "অজ্ঞাত হামলাকারীদের হাতে একজন নিহত হয়েছেন।",
        "মাদকসহ আটক হওয়া আসামিকে আদালতে পাঠানো হয়েছে।",
        "ছিনতাইকারীর হাত থেকে মোবাইল ও টাকা উদ্ধার করেছে পুলিশ।",
    ),
}


def all_prototype_sentences() -> list[str]:
    """Flat list of every prototype, preserving order per type."""
    out: list[str] = []
    for sents in PROTOTYPES.values():
        out.extend(sents)
    return out


def prototype_index_to_type(index: int) -> str:
    """Map a flat-list index back to its event type."""
    cursor = 0
    for et, sents in PROTOTYPES.items():
        if cursor <= index < cursor + len(sents):
            return et
        cursor += len(sents)
    raise IndexError(f"prototype index {index} out of range")
