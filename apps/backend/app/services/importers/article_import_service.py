from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.orm import Session

from app.services.article_import import ArticleImportService
from app.services.importers.jsonl_importer import import_jsonl_articles


@dataclass(frozen=True)
class UnifiedImportSummary:
    total_rows: int
    inserted: int
    duplicates: int
    failed: int
    failed_rows_sample: list[dict] = field(default_factory=list)


def import_articles(
    file_path: str | Path,
    file_type: str,
    db_session: Session,
    batch_size: int = 1000,
) -> UnifiedImportSummary:
    normalized_type = file_type.lower().strip()
    if normalized_type == "jsonl":
        summary = import_jsonl_articles(file_path, db_session, batch_size=batch_size)
        return UnifiedImportSummary(
            total_rows=summary.total_rows,
            inserted=summary.inserted,
            duplicates=summary.duplicates,
            failed=summary.failed,
            failed_rows_sample=summary.failed_rows_sample,
        )
    if normalized_type == "csv":
        summary = ArticleImportService(db_session).import_csv(file_path, batch_size=batch_size)
        return UnifiedImportSummary(
            total_rows=summary.total_rows,
            inserted=summary.imported_count,
            duplicates=summary.skipped_duplicate_count,
            failed=summary.skipped_missing_body_count,
            failed_rows_sample=[],
        )
    raise ValueError(f"Unsupported file_type: {file_type}")
