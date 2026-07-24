from fastapi.testclient import TestClient

from app.main import create_app

client = TestClient(create_app())


def test_published_lists_the_five_models_in_pipeline_order() -> None:
    """/ml/published reads the committed model_registry.yaml, so it works from a
    clean clone with no Drive mount and no scikit-learn artifacts present."""
    r = client.get("/ml/published")
    assert r.status_code == 200
    body = r.json()

    assert body["count"] == 5
    modules = [m["module"] for m in body["models"]]
    assert modules == [
        "event_detection",
        "event_classification",
        "evidence_selection",
        "named_entity_recognition",
        "relation_extraction",
    ]


def test_published_carries_real_metrics_and_silver_provenance() -> None:
    r = client.get("/ml/published")
    body = r.json()

    # Provenance must be first-class so the UI can never present silver as gold.
    assert "silver" in body["labels_are"].lower()

    by_module = {m["module"]: m for m in body["models"]}

    detector = by_module["event_detection"]
    assert detector["metrics"]["f1"] > 0.5           # a real number, not "TBD"
    assert detector["hf_url"] == "https://huggingface.co/saidylive/newsintel-relevance"
    # "note" is surfaced separately, never mixed into the numeric metrics.
    assert all(isinstance(v, (int, float)) for v in detector["metrics"].values())

    # The evidence selector must expose the honest domain figure, not only the
    # benchmark-inflated blended one.
    evidence = by_module["evidence_selection"]["metrics"]
    assert "recall_at_1_domain" in evidence
