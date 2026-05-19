"""Example pre-extraction check for a Bangla article."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newsintel_nlp import BanglaNewsPreExtractionPipeline


article = {
    "id": "demo-1",
    "title": "ঢাকায় বাসচাপায় ৩ জন নিহত",
    "section": "জেলা",
    "tags": ["সড়ক দুর্ঘটনা", "ঢাকা"],
    "published_iso": "2026-05-18T10:00:00+06:00",
    "body": "রাজধানীতে বাসচাপায় ৩ জন নিহত ও ৫ জন আহত হয়েছেন।",
}


if __name__ == "__main__":
    result = BanglaNewsPreExtractionPipeline().run(article)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str))
