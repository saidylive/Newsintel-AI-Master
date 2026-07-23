import json
from pathlib import Path

from app.services.importers.article_import_service import import_articles


def test_unified_import_service_supports_jsonl(db_session, tmp_path: Path) -> None:
    path = tmp_path / "articles.jsonl"
    path.write_text(
        json.dumps({"title": "খবর", "body": "বাস দুর্ঘটনায় আহত ৫ জন।"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = import_articles(path, "jsonl", db_session)

    assert summary.total_rows == 1
    assert summary.inserted == 1
    assert summary.failed == 0


def test_unified_import_service_supports_csv(db_session, tmp_path: Path) -> None:
    path = tmp_path / "articles.csv"
    path.write_text("title,body\nখবর,বাস দুর্ঘটনায় আহত ৫ জন।\n", encoding="utf-8")

    summary = import_articles(path, "csv", db_session)

    assert summary.total_rows == 1
    assert summary.inserted == 1
    assert summary.failed == 0
