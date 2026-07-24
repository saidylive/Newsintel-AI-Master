from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.models import (  # noqa: F401 - register mappers on the shared metadata
    AppSetting,
    Article,
    EventEntity,
    EventEvidence,
    EventExtractionJob,
    ExtractedEventStaging,
    NewsEvent,
    User,
)


@pytest.fixture()
def db_session() -> Session:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


@pytest.fixture()
def api():
    """A TestClient wired to a fresh in-memory database, with helpers to act as
    an admin, a viewer, or anonymously.

    Namespace fields:
        client          — unauthenticated TestClient
        admin / viewer  — Authorization header dicts for those roles
        session_factory — sessionmaker bound to the same in-memory DB
        login(email, password) -> access token
    """
    from app.db.session import get_db
    from app.main import create_app
    from app.schemas.auth import UserCreate
    from app.services import auth_service

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    ts = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def override_db():
        db = ts()
        try:
            yield db
        finally:
            db.close()

    app = create_app()
    app.dependency_overrides[get_db] = override_db
    client = TestClient(app)

    with ts() as db:
        auth_service.create_user(db, UserCreate(email="admin@test.local", password="supersecret-pw", role="admin"))
        auth_service.create_user(db, UserCreate(email="viewer@test.local", password="viewer-pw-123", role="viewer"))

    def login(email: str, password: str) -> str:
        resp = client.post("/auth/login", json={"email": email, "password": password})
        assert resp.status_code == 200, resp.text
        return resp.json()["access_token"]

    admin_token = login("admin@test.local", "supersecret-pw")
    viewer_token = login("viewer@test.local", "viewer-pw-123")

    try:
        yield SimpleNamespace(
            client=client,
            admin={"Authorization": f"Bearer {admin_token}"},
            viewer={"Authorization": f"Bearer {viewer_token}"},
            admin_token=admin_token,
            viewer_token=viewer_token,
            session_factory=ts,
            login=login,
        )
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
