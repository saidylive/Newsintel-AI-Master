from datetime import date

from pydantic import BaseModel


class AnalyticsSummary(BaseModel):
    event_count: int
    death_count: int
    injury_count: int
    arrest_count: int
    affected_count: int


class AnalyticsBucket(BaseModel):
    key: str | date | None
    event_count: int
    death_count: int
    injury_count: int
    arrest_count: int
    affected_count: int
