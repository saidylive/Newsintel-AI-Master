"""Single-article pipeline: prefilter → Pass1 → Pass2 → DB persist.

This is the production counterpart of the staging notebooks.

Stages
------
1. **Prefilter** (keyword regex only — fast, no ML model loading)
   Returns the list of candidate event types. If empty → skip LLM calls.
2. **Pass 1 — Classification**
   Calls the LLM once to confirm event type(s) and confidence.
   If no_event=True → done (status="no_event").
3. **Pass 2 — Structured Extraction**
   Calls the LLM once per confirmed event type to extract structured
   fields (location, counts, subtype, evidence sentences, …).
4. **Persist**
   Maps each Pass-2 event to a ``NewsEvent`` DB row and commits.

Usage (in a Celery task)
------------------------
>>> pipeline = ArticlePipeline(db, pass1_client, pass2_client)
>>> result = pipeline.process(article)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.models.article import Article
from app.models.event import EventEvidence, NewsEvent
from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.llm.pass1_client import Pass1Client
from newsintel_staging.llm.pass2_client import Pass2Client
from newsintel_staging.pipeline.prefilter import KEYWORD_REGEXES, KEYWORD_REGEXES_BN
from newsintel_staging.schemas.article import CanonicalArticle

logger = logging.getLogger(__name__)

# Pass-2 runs only for these event types (same as notebook pipeline).
SUPPORTED_EVENT_TYPES = ("accident", "disaster", "crime", "crop_report")


# ── Result ─────────────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    article_id: int
    status: str = "pending"          # filtered | no_event | done | error
    prefilter_types: list[str] = field(default_factory=list)
    pass1_event_types: list[str] = field(default_factory=list)
    events_saved: int = 0
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "article_id": self.article_id,
            "status": self.status,
            "prefilter_types": self.prefilter_types,
            "pass1_event_types": self.pass1_event_types,
            "events_saved": self.events_saved,
            "error": self.error,
        }


# ── Pipeline ───────────────────────────────────────────────────────────────

class ArticlePipeline:
    """Stateless pipeline runner. Inject a DB session + LLM clients."""

    def __init__(
        self,
        db: Session,
        pass1_client: Pass1Client,
        pass2_client: Pass2Client,
    ) -> None:
        self.db = db
        self.pass1 = pass1_client
        self.pass2 = pass2_client

    # ── Public ─────────────────────────────────────────────────────────────

    def process(self, article: Article) -> PipelineResult:
        result = PipelineResult(article_id=article.id)
        try:
            # Step 1 — prefilter (keyword only, no embedding)
            candidate_types = _prefilter_one(
                title=article.title or "",
                body=article.body or "",
                language=article.language or "en",
            )
            result.prefilter_types = candidate_types
            if not candidate_types:
                result.status = "filtered"
                logger.debug("article %s: prefilter → filtered out", article.id)
                return result

            # Step 2 — Pass 1: classify
            canonical = _to_canonical(article)
            try:
                p1_out = self.pass1.classify(canonical)
            except LLMClientError as exc:
                result.status = "error"
                result.error = f"pass1: {exc}"
                logger.warning("article %s pass1 error: %s", article.id, exc)
                return result

            if p1_out.no_event:
                result.status = "no_event"
                logger.debug("article %s: pass1 → no_event", article.id)
                return result

            confirmed_types = list({e.event_type for e in p1_out.events})
            result.pass1_event_types = confirmed_types
            logger.info("article %s: pass1 → %s", article.id, confirmed_types)

            # Step 3 — Pass 2: structured extraction per type
            saved = 0
            for event_type in confirmed_types:
                if event_type not in SUPPORTED_EVENT_TYPES:
                    continue
                try:
                    p2_out = self.pass2.extract(canonical, event_type)
                except LLMClientError as exc:
                    logger.warning(
                        "article %s pass2[%s] error: %s", article.id, event_type, exc
                    )
                    continue

                for ev in getattr(p2_out, "events", []):
                    news_event, evidence_records = _map_to_news_event(ev, article)
                    self.db.add(news_event)
                    if evidence_records:
                        news_event.evidence = evidence_records
                    saved += 1

            # Step 4 — persist
            if saved:
                self.db.commit()
            result.events_saved = saved
            result.status = "done"
            logger.info("article %s: done — %d event(s) saved", article.id, saved)

        except Exception as exc:  # noqa: BLE001
            self.db.rollback()
            result.status = "error"
            result.error = str(exc)
            logger.exception("article %s pipeline error", article.id)

        return result


# ── Helpers ────────────────────────────────────────────────────────────────

def _prefilter_one(title: str, body: str, language: str) -> list[str]:
    """Return candidate event types from keyword regex only (no embedding)."""
    text = f"{title}\n{body[:800]}"
    regexes = KEYWORD_REGEXES_BN if language == "bn" else KEYWORD_REGEXES
    return [t for t, pat in regexes.items() if pat.search(text)]


def _to_canonical(article: Article) -> CanonicalArticle:
    return CanonicalArticle(
        article_id=article.external_id or str(article.id),
        title=article.title or "",
        body=article.body or "",
        url=article.url or "",
        source=article.source or "unknown",
        published_at=article.published_at,
        collected_at=article.created_at,
        language=article.language or "en",
        body_hash=article.content_hash,
        word_count=article.word_count or 0,
    )


def _map_to_news_event(ev, article: Article) -> tuple[NewsEvent, list[EventEvidence]]:
    """Map any Pass-2 event model to a NewsEvent + EventEvidence rows."""
    event_type = getattr(ev, "event_type", "unknown")

    base = dict(
        article_id=article.id,
        event_type=event_type,
        location_text=getattr(ev, "location_text", None),
        summary=getattr(ev, "summary", None),
        confidence=getattr(ev, "confidence", None),
        extraction_model="pipeline_pass2",
    )

    if event_type == "accident":
        base.update(
            event_subtype=getattr(ev, "accident_subtype", None),
            death_count=getattr(ev, "death_count", None),
            injury_count=getattr(ev, "injury_count", None),
            affected_count=getattr(ev, "missing_count", None),  # missing → affected
            vehicle_count=len(getattr(ev, "vehicles_involved", None) or []) or None,
        )
    elif event_type == "disaster":
        damage_text = getattr(ev, "damage_amount_text", None)
        damage_currency = getattr(ev, "damage_currency", None)
        damage_note = f"{damage_text} {damage_currency}".strip() if damage_text else None
        base.update(
            event_subtype=getattr(ev, "disaster_subtype", None),
            death_count=getattr(ev, "death_count", None),
            injury_count=getattr(ev, "injury_count", None),
            affected_count=getattr(ev, "affected_count", None),
            victim_count=getattr(ev, "displaced_count", None),   # victim_count = displaced
        )
        if damage_note and base.get("summary"):
            base["summary"] = f"{base['summary']} [Damage: {damage_note}]"
        elif damage_note:
            base["summary"] = f"Damage: {damage_note}"
    elif event_type == "crime":
        weapons = getattr(ev, "weapons", None) or []
        base.update(
            event_subtype=getattr(ev, "crime_subtype", None),
            victim_count=getattr(ev, "victim_count", None),
            suspect_count=getattr(ev, "suspect_count", None),
            arrest_count=getattr(ev, "arrested_count", None),
            vehicle_count=len(weapons) or None,  # reuse vehicle_count for weapon count
        )
    elif event_type == "crop_report":
        crop_name = getattr(ev, "crop_name", None)
        yield_val = getattr(ev, "yield_value", None)
        yield_unit = getattr(ev, "yield_unit", None)
        season = getattr(ev, "season", None)
        area = getattr(ev, "area_hectares", None)
        year = getattr(ev, "production_year", None)
        # Build a structured summary with the crop-specific fields
        notes = []
        if season: notes.append(f"Season: {season}")
        if year: notes.append(f"Year: {year}")
        if area: notes.append(f"Area: {area} ha")
        if yield_val: notes.append(f"Yield: {yield_val} {yield_unit or ''}".strip())
        existing_summary = base.get("summary") or ""
        extra = " | ".join(notes)
        base.update(
            event_subtype=crop_name,
            summary=f"{existing_summary} [{extra}]".strip(" []") if extra else existing_summary or None,
        )

    news_event = NewsEvent(**base)

    # Build EventEvidence from evidence_spans (present on all event types)
    evidence_records = [
        EventEvidence(
            article_id=article.id,
            field_name=span.field,
            evidence_sentence=span.text,
        )
        for span in (getattr(ev, "evidence_spans", None) or [])
    ]

    return news_event, evidence_records
