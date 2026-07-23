import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Article


@dataclass(frozen=True)
class ArticleImportResult:
    imported_count: int
    skipped_duplicate_count: int
    skipped_missing_body_count: int
    total_rows: int


class ArticleImportService:
    optional_columns = {
        "title",
        "source",
        "source_type",
        "url",
        "published_at",
        "language",
        "external_id",
        "section",
        "author",
        "published_text",
        "word_count",
    }

    def __init__(self, db: Session):
        self.db = db

    def import_csv(self, csv_file_path: str | Path, batch_size: int = 500) -> ArticleImportResult:
        path = Path(csv_file_path)
        imported_count = 0
        duplicate_count = 0
        missing_body_count = 0
        total_rows = 0
        pending: list[Article] = []

        existing_hashes = set(self.db.scalars(select(Article.content_hash)).all())

        with path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if "body" not in (reader.fieldnames or []):
                raise ValueError("CSV must include a body column")

            for row in reader:
                total_rows += 1
                body = (row.get("body") or "").strip()
                if not body:
                    missing_body_count += 1
                    continue

                article = self._article_from_row(row, body)
                if article.content_hash in existing_hashes:
                    duplicate_count += 1
                    continue

                existing_hashes.add(article.content_hash)
                pending.append(article)
                if len(pending) >= batch_size:
                    self.db.add_all(pending)
                    self.db.flush()
                    imported_count += len(pending)
                    pending.clear()

        if pending:
            self.db.add_all(pending)
            self.db.flush()
            imported_count += len(pending)

        self.db.commit()
        return ArticleImportResult(imported_count, duplicate_count, missing_body_count, total_rows)

    def _article_from_row(self, row: dict[str, str | None], body: str) -> Article:
        title = self._clean(row.get("title"))
        source = self._clean(row.get("source"))
        return Article(
            external_id=self._clean(row.get("external_id")),
            source=source,
            source_type=self._clean(row.get("source_type")) or "csv",
            title=title,
            body=body,
            url=self._clean(row.get("url")),
            section=self._clean(row.get("section")),
            author=self._clean(row.get("author")),
            language=self._clean(row.get("language")) or "bn",
            published_at=self._parse_datetime(row.get("published_at")),
            published_text=self._clean(row.get("published_text")),
            word_count=self._parse_int(row.get("word_count")),
            content_hash=self.compute_content_hash(title=title, body=body, source=source),
        )

    @staticmethod
    def compute_content_hash(title: str | None, body: str, source: str | None) -> str:
        raw = "\n".join([(title or "").strip(), body.strip(), (source or "").strip()])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _clean(value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @staticmethod
    def _parse_datetime(value: str | None) -> datetime | None:
        if not value or not value.strip():
            return None
        cleaned = value.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)

    @staticmethod
    def _parse_int(value: str | None) -> int | None:
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
