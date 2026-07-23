# Extraction Schema

The LLM extraction boundary returns `ArticleEventExtractionResult`.

```json
{
  "article_id": "123",
  "has_event": true,
  "events": [
    {
      "event_type": "road_accident",
      "event_subtype": "bus_collision",
      "event_date": "2026-05-01",
      "location": {
        "country": "Bangladesh",
        "division": "Dhaka",
        "district": "Dhaka",
        "upazila": null,
        "location_text": "Dhaka"
      },
      "metrics": {
        "death_count": 1,
        "injury_count": 2,
        "arrest_count": null,
        "affected_count": null,
        "victim_count": null,
        "suspect_count": null,
        "vehicle_count": 1,
        "money_amount": null
      },
      "entities": {
        "persons": [],
        "organizations": [],
        "locations": ["Dhaka"],
        "vehicles": ["bus", "motorcycle"],
        "weapons": []
      },
      "summary": "One person died and two were injured in a bus crash.",
      "evidence_sentences": ["One person was killed and two were injured when a bus hit a motorcycle."],
      "confidence": 0.85
    }
  ],
  "rejection_reason": null
}
```

Raw output is always saved to `extracted_event_staging` first. Only validated and auto-promotable events are copied into `news_events`, `event_entities`, and `event_evidence`.
