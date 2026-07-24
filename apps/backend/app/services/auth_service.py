"""User persistence and authentication logic, independent of FastAPI."""
from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import hash_password, needs_rehash, verify_password
from app.models.user import User
from app.schemas.auth import UserCreate

logger = logging.getLogger(__name__)


def get_user_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(func.lower(User.email) == email.lower()))


def get_user_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def list_users(db: Session) -> list[User]:
    return list(db.scalars(select(User).order_by(User.created_at)))


def create_user(db: Session, data: UserCreate) -> User:
    if get_user_by_email(db, data.email):
        raise ValueError(f"a user with email {data.email!r} already exists")
    user = User(
        email=data.email,
        full_name=data.full_name,
        hashed_password=hash_password(data.password),
        role=data.role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, email: str, password: str) -> User | None:
    """Return the user on valid credentials, else None.

    Always runs a verify so a missing user and a wrong password take the same
    time (no user-enumeration timing signal). Transparently upgrades the stored
    hash if argon2 parameters have moved on.
    """
    user = get_user_by_email(db, email)
    stored = user.hashed_password if user else _DUMMY_HASH
    ok = verify_password(password, stored)
    if not user or not ok or not user.is_active:
        return None
    if needs_rehash(user.hashed_password):
        user.hashed_password = hash_password(password)
        db.commit()
    return user


def set_password(db: Session, user: User, new_password: str) -> None:
    user.hashed_password = hash_password(new_password)
    db.commit()


def ensure_initial_admin(db: Session) -> None:
    """Seed the first admin from settings when no users exist yet.

    Only runs on an empty users table, and only if a password is configured, so
    it is safe to call on every startup and never overwrites an existing account.
    """
    from app.core.config import get_settings

    if db.scalar(select(func.count()).select_from(User)):
        return
    settings = get_settings()
    if not settings.initial_admin_password:
        logger.info("auth, no users and no INITIAL_ADMIN_PASSWORD set — skipping admin seed")
        return
    create_user(db, UserCreate(
        email=settings.initial_admin_email,
        password=settings.initial_admin_password,
        full_name="Administrator",
        role="admin",
    ))
    logger.info("auth, seeded initial admin %s", settings.initial_admin_email)


# A real argon2 hash, computed once at import, used to equalise the timing of
# the "no such user" path with the "wrong password" path — verifying against it
# does the same work as verifying a genuine stored hash.
_DUMMY_HASH = hash_password("timing-equalization-placeholder")
