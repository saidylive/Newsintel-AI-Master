from datetime import datetime

from sqlalchemy import DateTime, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.types import JSONBType


class AppSetting(Base):
    """A runtime-editable configuration override.

    Only keys on the allowlist in ``app.services.settings_service`` may be
    written. Values are stored as JSON so booleans, numbers and strings all
    round-trip. Secrets (API keys) are deliberately NOT manageable here — they
    stay in the environment.
    """

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[object] = mapped_column(JSONBType, nullable=False)
    updated_by: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
