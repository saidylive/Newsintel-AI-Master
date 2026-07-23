from fastapi.testclient import TestClient

from app.main import create_app


def test_healthz_is_ok_without_touching_the_database() -> None:
    """Liveness must not depend on PostgreSQL — otherwise a database blip
    would restart every container instead of just draining traffic."""
    client = TestClient(create_app())
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readyz_reports_each_dependency_and_never_raises() -> None:
    """Readiness checks the database and answers either way. In the test
    environment there is no PostgreSQL, so 503 is the expected outcome — what
    matters is that the probe reports the failure rather than propagating it."""
    client = TestClient(create_app())
    response = client.get("/readyz")

    assert response.status_code in (200, 503)
    body = response.json()
    assert "database" in body["checks"]
    if response.status_code == 200:
        assert body["status"] == "ready"
    else:
        assert body["status"] == "not ready"
