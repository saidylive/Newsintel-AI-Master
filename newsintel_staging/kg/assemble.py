"""Build the per-incident NER input bundle from 13_promotion_payload.parquet.

Pure pandas — no LLM calls. Output: one row per incident with the exact
``bundle_text`` that notebook 02 will send to the model.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

import pandas as pd

from .prompts import format_event_context

logger = logging.getLogger(__name__)

#: Events whose combined evidence is shorter than this get the article-body
#: fallback appended (when a body lookup is provided).
MIN_EVIDENCE_CHARS = 120

#: Cap on the body excerpt so a 30k-char article can't blow up the prompt.
BODY_EXCERPT_CHARS = 1_500

#: Cap on evidence sentences per event (median is ~4; the tail is dupes).
MAX_EVIDENCE = 12


def _clean_str(value: Any) -> str | None:
    """None for NaN/empty — pandas NaN is truthy and leaks through ``or``."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip()
    return text or None


def _aslist(value: Any) -> list:
    """Parquet nested columns arrive as numpy arrays — normalize to list."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value) if isinstance(value, (list, tuple)) else []


def _evidence_texts(evidence: Any) -> list[str]:
    out: list[str] = []
    for item in _aslist(evidence):
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if text:
                out.append(text)
    return out[:MAX_EVIDENCE]


def _member_fields(members: Any) -> tuple[list[str], list[str]]:
    """Return (member_summaries, member_article_ids)."""
    summaries: list[str] = []
    article_ids: list[str] = []
    for item in _aslist(members):
        if isinstance(item, dict):
            s = str(item.get("summary") or "").strip()
            if s:
                summaries.append(s)
            aid = str(item.get("article_id") or "").strip()
            if aid:
                article_ids.append(aid)
    return summaries, article_ids


def build_kg_input(
    payload_df: pd.DataFrame,
    body_lookup: Mapping[str, str] | None = None,
    *,
    min_evidence_chars: int = MIN_EVIDENCE_CHARS,
) -> pd.DataFrame:
    """One bundle row per incident.

    Parameters
    ----------
    payload_df:
        The 13_promotion_payload frame.
    body_lookup:
        Optional ``{article_id: body}`` map used ONLY for incidents whose
        evidence is under *min_evidence_chars* — keeps prompts small.

    Returns
    -------
    DataFrame with columns:
        incident_id, event_type, subtype, canonical_date, district,
        n_members, n_evidence, ev_chars, used_body_fallback, bundle_text
    """
    rows: list[dict[str, Any]] = []
    for rec in payload_df.itertuples(index=False):
        evidence_texts = _evidence_texts(rec.evidence)
        member_summaries, member_ids = _member_fields(rec.members)
        ev_chars = sum(len(t) for t in evidence_texts)

        body_excerpt: str | None = None
        if body_lookup is not None and ev_chars < min_evidence_chars:
            for aid in member_ids:
                body = (body_lookup.get(aid) or "").strip()
                if body:
                    body_excerpt = body[:BODY_EXCERPT_CHARS]
                    break

        bundle_text = format_event_context(
            event_type=rec.event_type,
            subtype=_clean_str(rec.subtype),
            canonical_date=_clean_str(rec.canonical_date),
            district=_clean_str(rec.district),
            location_text=_clean_str(rec.location_text),
            summary=_clean_str(rec.summary),
            member_summaries=member_summaries,
            evidence_texts=evidence_texts,
            body_excerpt=body_excerpt,
        )

        rows.append(
            {
                "incident_id": rec.incident_id,
                "event_type": rec.event_type,
                "subtype": rec.subtype,
                "canonical_date": rec.canonical_date,
                "district": rec.district,
                "n_members": len(member_ids),
                "n_evidence": len(evidence_texts),
                "ev_chars": ev_chars,
                "used_body_fallback": body_excerpt is not None,
                "bundle_text": bundle_text,
            }
        )

    result = pd.DataFrame(rows)
    logger.info(
        "KG input assembled: %d incidents, %d with body fallback, "
        "median bundle %d chars",
        len(result),
        int(result["used_body_fallback"].sum()),
        int(result["bundle_text"].str.len().median()) if len(result) else 0,
    )
    return result


def explode_evidence_sentences(payload_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (incident, evidence sentence) — the datagen unit.

    Dedupes identical sentences within an incident and drops fragments
    under 20 chars (too little context to annotate).

    Columns: incident_id, event_type, article_id, sentence, n_chars
    """
    rows: list[dict[str, Any]] = []
    for rec in payload_df.itertuples(index=False):
        seen: set[str] = set()
        for item in _aslist(rec.evidence):
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if len(text) < 20 or text in seen:
                continue
            seen.add(text)
            rows.append(
                {
                    "incident_id": rec.incident_id,
                    "event_type": rec.event_type,
                    "article_id": str(item.get("article_id") or ""),
                    "sentence": text,
                    "n_chars": len(text),
                }
            )
    result = pd.DataFrame(rows)
    logger.info(
        "exploded %d incidents -> %d unique evidence sentences",
        len(payload_df), len(result),
    )
    return result


def member_article_ids(payload_df: pd.DataFrame) -> set[str]:
    """All article ids that belong to at least one incident."""
    ids: set[str] = set()
    for rec in payload_df.itertuples(index=False):
        _, member_ids = _member_fields(rec.members)
        ids.update(member_ids)
    return ids


def explode_article_sentences(
    payload_df: pd.DataFrame,
    articles_df: pd.DataFrame,
    *,
    min_chars: int = 20,
    max_chars: int = 600,
) -> pd.DataFrame:
    """One row per (article, sentence) over WHOLE member articles.

    This is the NER dataset-generation unit: full-article sentences match
    the inference distribution (notebook 03 runs on whole articles), while
    ``is_evidence`` marks sentences that overlap a verified evidence text —
    used to keep the training sample event-rich without excluding the
    background/all-O sentences the model must learn to leave untagged.

    Parameters
    ----------
    payload_df:
        13_promotion_payload frame (evidence + members per incident).
    articles_df:
        Columns ``article_id, title, body`` for the member articles.

    Returns
    -------
    Columns: article_id, incident_id, event_type, sentence, is_evidence, n_chars
    """
    from .bio import split_sentences

    ev_by_article: dict[str, list[str]] = {}
    incident_by_article: dict[str, tuple[str, str]] = {}
    for rec in payload_df.itertuples(index=False):
        for item in _aslist(rec.evidence):
            if isinstance(item, dict):
                aid = str(item.get("article_id") or "")
                text = str(item.get("text") or "").strip()
                if aid and text:
                    ev_by_article.setdefault(aid, []).append(text)
        _, member_ids = _member_fields(rec.members)
        for aid in member_ids:
            # first incident wins — every article maps to exactly ONE incident
            # so hash-bucket splits can never put one article in two splits
            incident_by_article.setdefault(aid, (rec.incident_id, rec.event_type))

    rows: list[dict[str, Any]] = []
    for art in articles_df.itertuples(index=False):
        aid = str(art.article_id)
        mapped = incident_by_article.get(aid)
        if mapped is None:
            continue
        incident_id, event_type = mapped
        evidences = ev_by_article.get(aid, [])
        title = _clean_str(getattr(art, "title", None))
        body = _clean_str(getattr(art, "body", None))
        text = "\n".join(p for p in (title, body) if p)
        seen: set[str] = set()
        for sent in split_sentences(text, min_chars=min_chars):
            if len(sent) > max_chars or sent in seen:
                continue
            seen.add(sent)
            is_ev = any(e in sent or sent in e for e in evidences)
            rows.append(
                {
                    "article_id": aid,
                    "incident_id": incident_id,
                    "event_type": event_type,
                    "sentence": sent,
                    "is_evidence": is_ev,
                    "n_chars": len(sent),
                }
            )

    result = pd.DataFrame(rows)
    if len(result):
        logger.info(
            "exploded %d articles -> %d sentences (%.0f%% evidence-matched)",
            articles_df.shape[0], len(result), 100 * result["is_evidence"].mean(),
        )
    return result


def sparse_member_ids(
    payload_df: pd.DataFrame, *, min_evidence_chars: int = MIN_EVIDENCE_CHARS
) -> set[str]:
    """Article ids needed for the body fallback — lets the notebook load
    ONLY those rows from the 1.2 GB cleaned-articles parquet."""
    needed: set[str] = set()
    for rec in payload_df.itertuples(index=False):
        ev_chars = sum(len(t) for t in _evidence_texts(rec.evidence))
        if ev_chars < min_evidence_chars:
            _, member_ids = _member_fields(rec.members)
            needed.update(member_ids)
    return needed
