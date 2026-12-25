"""SYNTHETIC fixtures for the Gold-300 tests. Nothing here is real news or a real label."""
from __future__ import annotations

import random

from ml.evaluation.gold300.common import POOLS, STRATA

_BN = "কখগঘচজটডতথদনপফবভমযরলশষসহ"
_SIGNS = ["", "া", "ি", "ু", "ে", "ো", "্র", "ঁ"]


def _bn_word(rng: random.Random) -> str:
    return "".join(rng.choice(_BN) + rng.choice(_SIGNS) for _ in range(rng.randint(2, 4)))


def synth_body(rng: random.Random, lang: str, n_words: int = 60) -> str:
    if lang == "bn":
        words = [_bn_word(rng) for _ in range(n_words)]
        return "কৃত্রিম " + " ".join(words) + "।"
    return "synthetic " + " ".join(f"w{rng.randrange(10**6)}x" for _ in range(n_words)) + "."


def synth_pool(n_per_cell: int = 60, seed: int = 1, strata=STRATA) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {p: [] for p in POOLS}
    for pool in POOLS:
        for st in strata:
            for i in range(n_per_cell):
                lang = "bn" if i % 2 else "en"
                out[pool].append({
                    "article_id": f"syn-{pool[5:8]}-{st[:4]}-{i:03d}",
                    "title": f"synthetic title {st} {i}", "body": synth_body(rng, lang),
                    "language": lang, "candidate_stratum": st,
                    "silver_label": st, "confidence": 0.9,
                })
    return out


def gold_row(aid: str, types: list[str], body: str, spans=None, **kw) -> dict:
    row = {"article_id": aid, "title": "t", "body": body, "language": "en",
           "label_provenance": "human_gold", "event_present": bool(types), "event_types": types,
           "location": None, "event_date": None,
           "counts": {"death_count": None, "injury_count": None, "affected_count": None},
           "evidence_spans": spans or [], "entities": [], "relations": [], "notes": ""}
    row.update(kw)
    return row
