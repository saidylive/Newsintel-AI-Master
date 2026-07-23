from app.models import Article
from app.services.extraction.ollama_client import BENGALI_SYSTEM_PROMPT, OllamaExtractionClient


VALID_BENGALI_CONTENT = """
{
  "article_id": "1",
  "has_event": true,
  "events": [
    {
      "event_type": "road_accident",
      "event_subtype": null,
      "event_date": null,
      "location": {
        "country": "Bangladesh",
        "division": null,
        "district": "Dhaka",
        "upazila": null,
        "location_text": "ঢাকা"
      },
      "metrics": {
        "death_count": 3,
        "injury_count": 5,
        "arrest_count": null,
        "affected_count": null,
        "victim_count": null,
        "suspect_count": null,
        "vehicle_count": null,
        "money_amount": null
      },
      "entities": {
        "persons": [],
        "organizations": [],
        "locations": ["ঢাকা"],
        "vehicles": [],
        "weapons": []
      },
      "summary": "ঢাকায় সড়ক দুর্ঘটনায় ৩ জন নিহত।",
      "evidence_sentences": ["ঢাকায় সড়ক দুর্ঘটনায় ৩ জন নিহত।"],
      "confidence": 0.9
    }
  ],
  "rejection_reason": null
}
"""


class FakeOllamaClient:
    def __init__(self):
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"message": {"content": VALID_BENGALI_CONTENT}}


def test_ollama_uses_bengali_prompt_when_language_is_bn() -> None:
    fake = FakeOllamaClient()
    client = OllamaExtractionClient(client=fake, model_name="test-model")
    article = Article(
        id=1,
        language="bn",
        source="Prothom Alo",
        section="জেলা",
        tags=["ঢাকা", "সড়ক দুর্ঘটনা"],
        title="সড়ক দুর্ঘটনা",
        body="ঢাকায় সড়ক দুর্ঘটনায় ৩ জন নিহত।",
        content_hash="x",
    )

    result = client.extract_events(article)

    assert result.has_event is True
    assert fake.calls[0]["messages"][0]["content"] == BENGALI_SYSTEM_PROMPT
    user_prompt = fake.calls[0]["messages"][1]["content"]
    assert "source: Prothom Alo" in user_prompt
    assert "section: জেলা" in user_prompt
    assert "tags: ঢাকা, সড়ক দুর্ঘটনা" in user_prompt
    assert "section ও tags শুধু hint হিসেবে ব্যবহার করুন" in user_prompt
    assert "evidence_sentences অবশ্যই মূল বাংলা বাক্য হবে" in user_prompt


def test_ollama_uses_bengali_prompt_when_text_contains_bengali() -> None:
    fake = FakeOllamaClient()
    client = OllamaExtractionClient(client=fake, model_name="test-model")

    client.extract_events({"id": 1, "title": "সড়ক দুর্ঘটনা", "body": "৩ জন নিহত।"})

    assert fake.calls[0]["messages"][0]["content"] == BENGALI_SYSTEM_PROMPT
