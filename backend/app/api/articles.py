import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import Article
from app.schemas.articles import (
    ArticleImportRequest,
    ArticleImportSummary,
    ArticleRead,
    UnifiedArticleImportSummary,
)
from app.services.article_import import ArticleImportService
from app.services.importers.article_import_service import import_articles

router = APIRouter(prefix="/articles", tags=["articles"])


@router.post("/import", response_model=UnifiedArticleImportSummary)
def import_article_file(
    request: ArticleImportRequest,
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    try:
        result = import_articles(request.file_path, request.file_type, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.__dict__


@router.post("/import-csv", response_model=ArticleImportSummary)
def import_csv(
    db: Annotated[Session, Depends(get_db)],
    file: UploadFile | None = File(default=None),
    file_path: str | None = Query(default=None),
) -> ArticleImportSummary:
    if not file and not file_path:
        raise HTTPException(status_code=400, detail="Provide either multipart file or file_path")

    path: str | Path
    temp_path: str | None = None
    if file:
        with NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
        path = temp_path
    else:
        path = Path(file_path or "")

    try:
        result = ArticleImportService(db).import_csv(path)
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)

    return ArticleImportSummary(**result.__dict__)


@router.get("", response_model=list[ArticleRead])
def list_articles(
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[Article]:
    return list(db.scalars(select(Article).order_by(Article.id.desc()).offset(offset).limit(limit)))


@router.get("/{article_id}", response_model=ArticleRead)
def get_article(article_id: int, db: Annotated[Session, Depends(get_db)]) -> Article:
    article = db.get(Article, article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")
    return article
