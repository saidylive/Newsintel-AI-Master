#!/usr/bin/env python
"""Publish the cleaned-article corpus to Hugging Face as two datasets.

Two repos, deliberately split so nothing copyrighted is ever made public:

- **public metadata** — ids, headline, url, source, timestamps, language,
  word_count, body_hash. NO article ``body``. Facts + a link back to the
  publisher, safe to share and cite.
- **private full text** — the complete cleaned parquet (bodies included), kept
  private for pipeline reproducibility. The article text remains © the original
  publishers and is not licensed for redistribution.

Dry-run by default: it builds the metadata parquet + dataset cards locally and
prints the exact plan, uploading NOTHING. Pass ``--publish`` to create the repos
and upload. Auth is yours — the token is resolved from the environment / .env /
``hf auth login`` (never stored here); run ``hf auth login`` with a WRITE token
first, or set ``HF_TOKEN``.

    # dry run — see the plan, write artifacts locally, upload nothing
    NEWSINTEL_ROOT=/path/to/data-checkout \
      python scripts/publish_dataset.py --namespace <hf-user-or-org>

    # actually publish
    NEWSINTEL_ROOT=/path/to/data-checkout \
      python scripts/publish_dataset.py --namespace <hf-user-or-org> --publish

    # just one side, or a stricter public set (drop headlines too)
    python scripts/publish_dataset.py --namespace me --only public --exclude-titles
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml.publishing.publish import _resolve_hf_token  # noqa: E402

# Allowlist (not a denylist) so a new full-text column can never leak by default.
PUBLIC_COLUMNS = [
    "article_id", "title", "url", "source",
    "published_at", "collected_at", "language", "word_count", "body_hash",
]
FULLTEXT_MARKER = "body"  # the column that must never reach the public repo

DEFAULT_PUBLIC_NAME = "newsintel-bd-news-metadata"
DEFAULT_PRIVATE_NAME = "newsintel-bd-news-fulltext"

# Upstream provenance: (publisher, language, upstream articles, start, end, Kaggle slug).
# Sizes/coverage are the upstream datasets'; the published parquet is the cleaned,
# deduplicated result drawn from these.
SOURCES = [
    ("prothom-alo", "BN", 1_053_094, "2020-03-21", "2022-04-08", "ebiswas/bangla-largest-newspaper-dataset"),
    ("jugantor", "BN", 699_581, "2013-04-29", "2022-03-31", "ebiswas/bangla-largest-newspaper-dataset"),
    ("ittefaq", "BN", 486_721, "2013-04-18", "2022-01-27", "ebiswas/bangla-largest-newspaper-dataset"),
    ("bdnews24", "BN", 410_559, "2007-06-01", "2019-10-09", "peyash/bdnews24-corpus"),
    ("prothomalo", "BN", 186_382, "2022-07-14", "2025-08-12", "saifkhancse/prothomalo-dataset"),
    ("bdpratidin", "BN", 107_107, "2017-12-13", "2020-09-08", "shakirulhasan/bangla-news-datasets-from-bdpratidin"),
    ("thedailystar", "EN", 6_218, "2015-02-11", "2025-05-22", "sanjidh090/resultpf"),
    ("thefinancialexpress", "EN", 2_693, "2017-10-24", "2025-05-24", "sanjidh090/resultpf"),
    ("unknown", "EN", 1_169, "2017-10-01", "2022-06-06", "sanjidh090/resultpf"),
]


def _sources_section() -> str:
    """Markdown provenance table + de-duplicated list of source Kaggle datasets."""
    rows = "\n".join(
        f"| {pub} | {lang} | {n:,} | {start} → {end} | "
        f"[{slug}](https://www.kaggle.com/datasets/{slug}) |"
        for pub, lang, n, start, end, slug in SOURCES
    )
    slugs = sorted({s[5] for s in SOURCES})
    credits = "\n".join(f"- [{s}](https://www.kaggle.com/datasets/{s})" for s in slugs)
    return (
        "Aggregated and deduplicated from the following upstream Kaggle datasets "
        "(upstream sizes and coverage shown; the parquet here is the cleaned, "
        "deduplicated result):\n\n"
        "| Publisher | Lang | Articles (upstream) | Coverage | Source (Kaggle) |\n"
        "|---|---|---|---|---|\n"
        f"{rows}\n\n"
        f"**Source datasets:**\n\n{credits}\n"
    )


def _default_source() -> Path:
    root = os.environ.get("NEWSINTEL_ROOT")
    base = Path(root) if root else REPO_ROOT
    return base / "data" / "staging" / "02_cleaned_articles.parquet"


COLUMN_DOCS = {
    "article_id": "stable article id",
    "title": "headline",
    "url": "canonical article URL — fetch full text from the publisher",
    "source": "publisher",
    "published_at": "publication timestamp",
    "collected_at": "scrape / collection timestamp",
    "language": "`bn` / `en`",
    "word_count": "body length in words",
    "body_hash": "hash of the (excluded) body — for dedup / joins",
}


def _public_card(namespace: str, columns: list[str], rows: int) -> str:
    col_rows = "\n".join(f"| `{c}` | {COLUMN_DOCS.get(c, '')} |" for c in columns)
    return f"""---
license: cc-by-4.0
language:
- bn
- en
pretty_name: NewsIntel BD News — Metadata
size_categories:
- 100K<n<1M
tags:
- news
- bangladesh
- public-safety
- metadata
---

# NewsIntel BD News — Metadata (derived)

Article-level **metadata and derived fields** for ~{rows:,} Bangladeshi news
articles, used to build the [NewsIntel AI](https://github.com/saidylive/Newsintel-AI-Master)
event-extraction models.

> **Full article text is intentionally excluded.** The article bodies remain the
> copyright of the original publishers (bdnews24, Prothom Alo, and others). This
> repo ships only non-substantive metadata and headlines so it can be shared and
> cited without redistributing copyrighted text. Use the `url` column to fetch
> full text from the publisher under their own terms.

## Provenance

{_sources_section()}
Attribution does not transfer any rights in the underlying articles — see
**Licensing**.

## Columns

| column | description |
|---|---|
{col_rows}

## Licensing

The **compilation of metadata/facts** in this repo is offered under
**CC-BY-4.0**. The **underlying article text is NOT licensed here** and remains
© its publishers; this dataset does not contain it.
"""


def _private_card(rows: int) -> str:
    return f"""---
license: other
language:
- bn
- en
pretty_name: NewsIntel BD News — Full Text (private)
viewer: false
tags:
- news
- bangladesh
- private
---

# NewsIntel BD News — Full Text (PRIVATE)

**Private** dataset: the complete cleaned article corpus (~{rows:,} rows, bodies
included) used to build the NewsIntel AI pipeline.

> Kept private because the article text is © the original publishers
> (bdnews24, Prothom Alo, and others) and is **not licensed for redistribution**.
> For internal pipeline reproducibility only — do not make this public or share
> it. The public, shareable counterpart is the metadata-only dataset.

## Provenance

{_sources_section()}
"""


def _build_metadata_parquet(source: Path, exclude_titles: bool) -> tuple[Path, list[str], int]:
    available = set(pq.ParquetFile(source).schema.names)
    selected = [c for c in PUBLIC_COLUMNS if c in available]
    if exclude_titles and "title" in selected:
        selected.remove("title")
    assert FULLTEXT_MARKER not in selected, "refusing to publish the body column"

    table = pq.read_table(source, columns=selected)  # column pushdown — body never read
    out = source.with_name("02_cleaned_articles.metadata.parquet")
    pq.write_table(table, out)
    return out, selected, table.num_rows


def _upload(api, repo_id: str, private: bool, files: list[tuple[Path, str]], token: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private,
                    exist_ok=True, token=token)
    for local, path_in_repo in files:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                        repo_id=repo_id, repo_type="dataset", token=token)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--namespace", required=True, help="HF user or org")
    p.add_argument("--source", type=Path, default=None,
                   help=f"cleaned parquet (default: {_default_source()})")
    p.add_argument("--public-name", default=DEFAULT_PUBLIC_NAME)
    p.add_argument("--private-name", default=DEFAULT_PRIVATE_NAME)
    p.add_argument("--only", choices=["public", "private"], help="publish just one side")
    p.add_argument("--exclude-titles", action="store_true",
                   help="also drop `title` from the public set (stricter)")
    p.add_argument("--publish", action="store_true",
                   help="actually create repos + upload (default: dry run)")
    args = p.parse_args(argv)

    source = args.source or _default_source()
    if not source.exists():
        raise SystemExit(f"source parquet not found: {source}\n"
                         f"set NEWSINTEL_ROOT to the checkout that holds data/staging, "
                         f"or pass --source")

    do_public = args.only in (None, "public")
    do_private = args.only in (None, "private")
    public_repo = f"{args.namespace}/{args.public_name}"
    private_repo = f"{args.namespace}/{args.private_name}"

    total_rows = pq.ParquetFile(source).metadata.num_rows
    print(f"source, {source}, {total_rows:,} rows", flush=True)

    build_dir = source.parent
    if do_public:
        meta_path, cols, meta_rows = _build_metadata_parquet(source, args.exclude_titles)
        (build_dir / "README.public.md").write_text(_public_card(args.namespace, cols, meta_rows))
        print(f"public, {public_repo}, {meta_rows:,} rows, columns: {', '.join(cols)}", flush=True)
        print(f"       metadata parquet -> {meta_path}", flush=True)
    if do_private:
        (build_dir / "README.private.md").write_text(_private_card(total_rows))
        print(f"private, {private_repo}, {total_rows:,} rows, full text (body included)", flush=True)

    if not args.publish:
        print("\ndry run — nothing uploaded. re-run with --publish to create repos + upload.",
              flush=True)
        return 0

    token, token_src = _resolve_hf_token(REPO_ROOT)
    if not token:
        raise SystemExit("no HF token found. run `hf auth login` with a WRITE token, "
                         "or set HF_TOKEN, then retry.")
    print(f"token, source {token_src}", flush=True)

    from huggingface_hub import HfApi
    api = HfApi()

    if do_public:
        _upload(api, public_repo, private=False, token=token, files=[
            (meta_path, "02_cleaned_articles.metadata.parquet"),
            (build_dir / "README.public.md", "README.md"),
        ])
        print(f"published, https://huggingface.co/datasets/{public_repo}", flush=True)
    if do_private:
        _upload(api, private_repo, private=True, token=token, files=[
            (source, "02_cleaned_articles.parquet"),
            (build_dir / "README.private.md", "README.md"),
        ])
        print(f"published, https://huggingface.co/datasets/{private_repo} (private)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
