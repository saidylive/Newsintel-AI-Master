"""Per-type prototype sentences for the embedding-based prefilter signal.

These are hand-written exemplars of what each target event type looks
like in English Bangladeshi news. The prefilter computes
sentence-transformer cosine similarity between each article and these
prototypes; if any cosine is above the threshold, the article passes
the embedding signal.

Add prototypes here when you find consistently-missed event articles
during prefilter tuning. Each prototype should be one short sentence
(~12–25 words) that captures the **gist** of a typical event of that
type, not the article-level framing.
"""

from __future__ import annotations

PROTOTYPES: dict[str, tuple[str, ...]] = {
    "accident": (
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
    ),
    "disaster": (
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
    ),
    "crop_report": (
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
    ),
    "crime": (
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
