from pathlib import Path

from app.models import Article
from app.services.article_import import ArticleImportService


def test_article_import_skips_duplicates(db_session, tmp_path: Path) -> None:
    csv_path = tmp_path / "articles.csv"
    csv_path.write_text(
        "title,body,source\n"
        "Crash,One person died in a bus crash.,Daily News\n"
        "Crash,One person died in a bus crash.,Daily News\n",
        encoding="utf-8",
    )

    result = ArticleImportService(db_session).import_csv(csv_path)

    assert result.imported_count == 1
    assert result.skipped_duplicate_count == 1
    assert db_session.query(Article).count() == 1
