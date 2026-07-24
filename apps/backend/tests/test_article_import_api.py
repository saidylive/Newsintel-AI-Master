import json
from pathlib import Path


def test_article_import_endpoint_jsonl(api, tmp_path: Path) -> None:
    path = tmp_path / "articles.jsonl"
    path.write_text(
        json.dumps({"title": "খবর", "body": "বাস দুর্ঘটনায় আহত ৫ জন।"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # /articles/import is a write endpoint and now requires an admin token.
    response = api.client.post(
        "/articles/import",
        json={"file_path": str(path), "file_type": "jsonl"},
        headers=api.admin,
    )

    assert response.status_code == 200, response.text
    assert response.json()["inserted"] == 1


def test_article_import_requires_authentication(api, tmp_path: Path) -> None:
    path = tmp_path / "articles.jsonl"
    path.write_text(json.dumps({"title": "x", "body": "y"}) + "\n", encoding="utf-8")

    # No token → 401.
    anon = api.client.post(
        "/articles/import", json={"file_path": str(path), "file_type": "jsonl"}
    )
    assert anon.status_code == 401

    # Viewer role → 403 (authenticated, but not an admin).
    viewer = api.client.post(
        "/articles/import",
        json={"file_path": str(path), "file_type": "jsonl"},
        headers=api.viewer,
    )
    assert viewer.status_code == 403
