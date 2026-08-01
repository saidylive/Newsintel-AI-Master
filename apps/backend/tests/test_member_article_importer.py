"""Tests for the member-article body importer."""
from __future__ import annotations

import pandas as pd
from sqlalchemy import func, select

from app.models import Article
from app.services.importers.member_article_importer import MemberArticleImportService


def _payload(tmp_path, member_ids_per_incident: list[list[str]]):
    rows = []
    for i, ids in enumerate(member_ids_per_incident):
        rows.append({
            "incident_id": f"inc_{i}",
            "members": [{"article_id": a, "event_index": 0} for a in ids],
        })
    path = tmp_path / "13_promotion_payload.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def _articles(tmp_path, rows: list[dict]):
    base = {
        "article_id": "", "title": "T", "body": "B", "url": None, "source": "Src",
        "published_at": "2023-01-01", "language": "bn", "word_count": 10, "body_hash": "",
    }
    full = [{**base, **r, "body_hash": r.get("body_hash", f"h_{r['article_id']}")} for r in rows]
    path = tmp_path / "02_cleaned_articles.parquet"
    pd.DataFrame(full).to_parquet(path)
    return path


def test_imports_only_member_articles(db_session, tmp_path):
    payload = _payload(tmp_path, [["a1", "a2"]])
    articles = _articles(tmp_path, [
        {"article_id": "a1", "body": "body one", "title": "One"},
        {"article_id": "a2", "body": "body two", "title": "Two"},
        {"article_id": "a3", "body": "not a member", "title": "Three"},  # must be skipped
    ])
    result = MemberArticleImportService(db_session).import_member_articles(payload, articles)

    assert result.member_article_ids == 2
    assert result.inserted == 2
    imported = {a.external_id for a in db_session.scalars(select(Article)).all()}
    assert imported == {"a1", "a2"}  # a3 (non-member) excluded
    a1 = db_session.scalar(select(Article).where(Article.external_id == "a1"))
    assert a1.body == "body one"
    assert a1.source_type == "staging"


def test_reimport_skips_existing(db_session, tmp_path):
    payload = _payload(tmp_path, [["a1"]])
    articles = _articles(tmp_path, [{"article_id": "a1", "body": "b", "title": "One"}])
    MemberArticleImportService(db_session).import_member_articles(payload, articles)
    result = MemberArticleImportService(db_session).import_member_articles(payload, articles)

    assert result.inserted == 0
    assert result.skipped_existing == 1
    assert db_session.scalar(select(func.count()).select_from(Article)) == 1


def test_missing_body_counted_not_inserted(db_session, tmp_path):
    payload = _payload(tmp_path, [["a1", "a2"]])
    articles = _articles(tmp_path, [
        {"article_id": "a1", "body": "ok", "title": "One"},
        {"article_id": "a2", "body": None, "title": "Two"},
    ])
    result = MemberArticleImportService(db_session).import_member_articles(payload, articles)
    assert result.inserted == 1
    assert result.missing_body == 1
