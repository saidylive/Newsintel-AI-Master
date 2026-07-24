"""Admin config (runtime settings) and user-management tests."""


def test_config_requires_admin(api) -> None:
    assert api.client.get("/admin/config").status_code == 401
    assert api.client.get("/admin/config", headers=api.viewer).status_code == 403
    assert api.client.get("/admin/config", headers=api.admin).status_code == 200


def test_config_lists_allowlisted_settings_with_defaults(api) -> None:
    r = api.client.get("/admin/config", headers=api.admin)
    settings = {s["key"]: s for s in r.json()["settings"]}
    assert "llm_provider" in settings
    # Secrets must never be exposed here.
    assert "groq_api_key" not in settings
    assert "jwt_secret" not in settings
    assert settings["llm_provider"]["source"] == "env-default"


def test_set_and_reset_a_setting(api) -> None:
    put = api.client.put("/admin/config/llm_provider", json={"value": "ollama"}, headers=api.admin)
    assert put.status_code == 200
    assert put.json()["value"] == "ollama"

    listed = {s["key"]: s for s in api.client.get("/admin/config", headers=api.admin).json()["settings"]}
    assert listed["llm_provider"]["value"] == "ollama"
    assert listed["llm_provider"]["source"] == "override"

    # reset → back to env default
    assert api.client.delete("/admin/config/llm_provider", headers=api.admin).status_code == 204
    listed = {s["key"]: s for s in api.client.get("/admin/config", headers=api.admin).json()["settings"]}
    assert listed["llm_provider"]["source"] == "env-default"


def test_invalid_enum_value_is_422(api) -> None:
    r = api.client.put("/admin/config/llm_provider", json={"value": "not-a-provider"}, headers=api.admin)
    assert r.status_code == 422


def test_out_of_range_int_is_422(api) -> None:
    r = api.client.put("/admin/config/extraction_max_attempts", json={"value": 99}, headers=api.admin)
    assert r.status_code == 422


def test_unknown_key_is_404(api) -> None:
    r = api.client.put("/admin/config/jwt_secret", json={"value": "hax"}, headers=api.admin)
    assert r.status_code == 404


def test_admin_can_create_and_manage_users(api) -> None:
    created = api.client.post(
        "/admin/users",
        json={"email": "editor@test.local", "password": "editor-strong-pw", "role": "admin"},
        headers=api.admin,
    )
    assert created.status_code == 201
    uid = created.json()["id"]

    # duplicate email → 409
    dup = api.client.post(
        "/admin/users",
        json={"email": "editor@test.local", "password": "another-pw-123", "role": "admin"},
        headers=api.admin,
    )
    assert dup.status_code == 409

    # deactivate
    patched = api.client.patch(f"/admin/users/{uid}", json={"is_active": False}, headers=api.admin)
    assert patched.status_code == 200 and patched.json()["is_active"] is False

    # a deactivated user cannot log in
    assert api.client.post(
        "/auth/login", json={"email": "editor@test.local", "password": "editor-strong-pw"}
    ).status_code == 401


def test_users_endpoint_requires_admin(api) -> None:
    assert api.client.get("/admin/users").status_code == 401
    assert api.client.get("/admin/users", headers=api.viewer).status_code == 403
    assert api.client.get("/admin/users", headers=api.admin).status_code == 200


def test_provider_override_reaches_the_extraction_factory(api) -> None:
    """Setting llm_provider in the admin panel changes which client the
    extraction factory builds — the override is not merely stored."""
    from app.services.extraction.factory import create_extraction_client
    from app.services.extraction.fake_client import FakeExtractionClient
    from app.services.extraction.ollama_client import OllamaExtractionClient

    with api.session_factory() as db:
        # default (fake) with no override
        assert isinstance(create_extraction_client(db=db), FakeExtractionClient)

    api.client.put("/admin/config/llm_provider", json={"value": "ollama"}, headers=api.admin)

    with api.session_factory() as db:
        assert isinstance(create_extraction_client(db=db), OllamaExtractionClient)
