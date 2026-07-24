"""Authentication, authorization, and route-protection tests."""


def test_login_success_returns_token_pair(api) -> None:
    r = api.client.post("/auth/login", json={"email": "admin@test.local", "password": "supersecret-pw"})
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"] and body["refresh_token"]


def test_login_wrong_password_is_401_with_generic_message(api) -> None:
    r = api.client.post("/auth/login", json={"email": "admin@test.local", "password": "nope"})
    assert r.status_code == 401
    # No enumeration signal: same message whether the user exists or not.
    assert r.json()["detail"] == "Invalid email or password"
    r2 = api.client.post("/auth/login", json={"email": "ghost@test.local", "password": "nope"})
    assert r2.status_code == 401
    assert r2.json()["detail"] == "Invalid email or password"


def test_me_returns_current_user(api) -> None:
    r = api.client.get("/auth/me", headers=api.admin)
    assert r.status_code == 200
    assert r.json()["email"] == "admin@test.local"
    assert r.json()["role"] == "admin"
    assert "hashed_password" not in r.json()


def test_me_without_token_is_401(api) -> None:
    assert api.client.get("/auth/me").status_code == 401


def test_refresh_issues_new_tokens(api) -> None:
    tokens = api.client.post(
        "/auth/login", json={"email": "admin@test.local", "password": "supersecret-pw"}
    ).json()
    r = api.client.post("/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert r.status_code == 200
    assert r.json()["access_token"]


def test_access_token_cannot_be_used_as_refresh(api) -> None:
    # The type claim must prevent cross-use.
    r = api.client.post("/auth/refresh", json={"refresh_token": api.admin_token})
    assert r.status_code == 401


def test_refresh_token_cannot_authenticate_a_request(api) -> None:
    tokens = api.client.post(
        "/auth/login", json={"email": "admin@test.local", "password": "supersecret-pw"}
    ).json()
    r = api.client.get("/auth/me", headers={"Authorization": f"Bearer {tokens['refresh_token']}"})
    assert r.status_code == 401


def test_change_password_then_login_with_new(api) -> None:
    r = api.client.post(
        "/auth/change-password",
        json={"current_password": "supersecret-pw", "new_password": "a-new-strong-pw"},
        headers=api.admin,
    )
    assert r.status_code == 204
    assert api.client.post(
        "/auth/login", json={"email": "admin@test.local", "password": "a-new-strong-pw"}
    ).status_code == 200
    assert api.client.post(
        "/auth/login", json={"email": "admin@test.local", "password": "supersecret-pw"}
    ).status_code == 401


def test_change_password_wrong_current_is_400(api) -> None:
    r = api.client.post(
        "/auth/change-password",
        json={"current_password": "WRONG", "new_password": "another-strong-pw"},
        headers=api.admin,
    )
    assert r.status_code == 400


def test_health_probes_stay_open(api) -> None:
    assert api.client.get("/healthz").status_code == 200
    assert api.client.get("/readyz").status_code in (200, 503)


def test_public_reads_stay_open(api) -> None:
    # /ml/published needs no data and no auth.
    assert api.client.get("/ml/published").status_code == 200
    # pipeline status/config are reads.
    assert api.client.get("/pipeline/status").status_code == 200


def test_write_endpoints_require_admin(api) -> None:
    # Authorization only — that admin can actually run these (with data) is
    # covered by the endpoints' own tests (e.g. article import).
    for method, path in [
        ("post", "/extraction/jobs/create"),
        ("post", "/pipeline/cancel"),
        ("post", "/pipeline/reset"),
        ("post", "/articles/import"),
    ]:
        # anonymous → 401
        assert getattr(api.client, method)(path, json={}).status_code == 401
        # authenticated but non-admin → 403
        assert getattr(api.client, method)(path, json={}, headers=api.viewer).status_code == 403
