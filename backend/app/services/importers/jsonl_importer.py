import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Article


@dataclass(frozen=True)
class JsonlImportSummary:
    total_rows: int
    inserted: int
    duplicates: int
    failed: int
    failed_rows_sample: list[dict] = field(default_factory=list)


def iter_jsonl(file_path: str | Path):
    path = Path(file_path)
    with path.open("r", encoding="utf-8", errors="replace") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield line_number, json.loads(stripped), None
            except json.JSONDecodeError as exc:
                yield line_number, None, f"Invalid JSON: {exc.msg}"


def normalize_jsonl_article(row: dict) -> Article:
    body = _clean(row.get("body"))
    if not body:
        raise ValueError("Missing body")

    url = _clean(row.get("url"))
    title = _clean(row.get("title"))
    tags = row.get("tags") if isinstance(row.get("tags"), list) else None
    source = _clean(row.get("source")) or infer_source_from_url(url)

    return Article(
        external_id=_clean(row.get("external_id")) or url,
        source=source,
        source_type="jsonl",
        url=url,
        title=title,
        body=body,
        section=_clean(row.get("section")),
        author=_clean(row.get("author")),
        tags=tags,
        language=_clean(row.get("language")) or "bn",
        published_at=_parse_datetime(row.get("published_iso") or row.get("published_at")),
        published_text=_clean(row.get("published_text")),
        word_count=_parse_int(row.get("word_count")),
        raw_payload=row,
        content_hash=compute_jsonl_content_hash(url=url, title=title, body=body),
    )


def import_jsonl_articles(
    file_path: str | Path,
    db_session: Session,
    batch_size: int = 1000,
) -> JsonlImportSummary:
    total_rows = 0
    inserted = 0
    duplicates = 0
    failed = 0
    failed_rows_sample: list[dict] = []
    pending: list[Article] = []
    existing_hashes = set(db_session.scalars(select(Article.content_hash)).all())

    for line_number, row, error in iter_jsonl(file_path):
        total_rows += 1
        if error:
            failed += 1
            _append_failure(failed_rows_sample, line_number, error)
            continue

        try:
            article = normalize_jsonl_article(row or {})
        except Exception as exc:
            failed += 1
            _append_failure(failed_rows_sample, line_number, str(exc), row)
            continue

        if article.content_hash in existing_hashes:
            duplicates += 1
            continue

        existing_hashes.add(article.content_hash)
        pending.append(article)
        if len(pending) >= batch_size:
            db_session.add_all(pending)
            db_session.flush()
            inserted += len(pending)
            pending.clear()

    if pending:
        db_session.add_all(pending)
        db_session.flush()
        inserted += len(pending)

    db_session.commit()
    return JsonlImportSummary(total_rows, inserted, duplicates, failed, failed_rows_sample)


def infer_source_from_url(url: str | None) -> str | None:
    if not url:
        return None
    hostname = urlparse(url).hostname or ""
    hostname = hostname.removeprefix("www.")
    known_sources = {
        "prothomalo.com": "Prothom Alo",
        "thedailystar.net": "The Daily Star",
        "bdnews24.com": "bdnews24",
        "jugantor.com": "Jugantor",
        "kalerkantho.com": "Kaler Kantho",
    }
    return known_sources.get(hostname, hostname or None)


def compute_jsonl_content_hash(url: str | None, title: str | None, body: str) -> str:
    raw = "\n".join([(url or "").strip(), (title or "").strip(), body.strip()])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _append_failure(
    failures: list[dict],
    line_number: int,
    error: str,
    row: dict | None = None,
    limit: int = 10,
) -> None:
    if len(failures) >= limit:
        return
    failures.append({"line_number": line_number, "error": error, "row": row})


def _clean(value) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _parse_datetime(value) -> datetime | None:
    if not value:
        return None
    cleaned = str(value).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def _parse_int(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
