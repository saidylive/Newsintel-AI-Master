import json
from pathlib import Path

from app.models import Article
from app.services.importers.jsonl_importer import import_jsonl_articles, normalize_jsonl_article


def _write_jsonl(path: Path, rows: list[dict | str]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(row if isinstance(row, str) else json.dumps(row, ensure_ascii=False))
            file.write("\n")


def _valid_row(body: str = "বাস দুর্ঘটনায় ৩ জন নিহত।") -> dict:
    return {
        "url": "https://www.prothomalo.com/bangladesh/district/3iru3l9nzk",
        "title": "সড়ক দুর্ঘটনায় নিহত",
        "section": "জেলা",
        "author": "প্রতিনিধি",
        "published_iso": "2025-08-12T04:27:36+00:00",
        "published_text": "প্রকাশ: ১২ আগস্ট ২০২৫, ০৪: ২৭",
        "tags": ["চাঁদপুর", "চট্টগ্রাম বিভাগ"],
        "body": body,
        "word_count": 187,
    }


def test_jsonl_valid_row_import(db_session, tmp_path: Path) -> None:
    path = tmp_path / "articles.jsonl"
    _write_jsonl(path, [_valid_row()])

    summary = import_jsonl_articles(path, db_session)

    assert summary.total_rows == 1
    assert summary.inserted == 1
    article = db_session.query(Article).one()
    assert article.source == "Prothom Alo"
    assert article.source_type == "jsonl"
    assert article.section == "জেলা"
    assert article.author == "প্রতিনিধি"
    assert article.tags == ["চাঁদপুর", "চট্টগ্রাম বিভাগ"]
    assert article.language == "bn"
    assert article.word_count == 187
    assert article.raw_payload["published_text"].startswith("প্রকাশ")


def test_jsonl_invalid_json_handling(db_session, tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    _write_jsonl(path, ["{bad json"])

    summary = import_jsonl_articles(path, db_session)

    assert summary.total_rows == 1
    assert summary.failed == 1
    assert "Invalid JSON" in summary.failed_rows_sample[0]["error"]


def test_jsonl_missing_body_handling(db_session, tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    row = _valid_row(body="")
    _write_jsonl(path, [row])

    summary = import_jsonl_articles(path, db_session)

    assert summary.failed == 1
    assert summary.inserted == 0
    assert "Missing body" in summary.failed_rows_sample[0]["error"]


def test_jsonl_duplicate_content_hash_skip(db_session, tmp_path: Path) -> None:
    path = tmp_path / "dup.jsonl"
    row = _valid_row()
    _write_jsonl(path, [row, row])

    summary = import_jsonl_articles(path, db_session)

    assert summary.inserted == 1
    assert summary.duplicates == 1


def test_source_inference_from_prothom_alo_url() -> None:
    article = normalize_jsonl_article(_valid_row())

    assert article.source == "Prothom Alo"
