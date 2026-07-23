# JSONL Article Import

NewsIntel AI supports JSONL article import alongside CSV import. JSONL is useful for Bengali news crawlers because each line can preserve the original scraped article payload.

## Supported JSONL Structure

Each line should be one JSON object:

```json
{
  "url": "https://www.prothomalo.com/bangladesh/district/3iru3l9nzk",
  "title": "চাঁদপুর সিটি কলেজের একাডেমিক স্বীকৃতি স্থগিত",
  "section": "জেলা",
  "author": "প্রতিনিধি",
  "published_iso": "2025-08-12T04:27:36+00:00",
  "published_text": "প্রকাশ: ১২ আগস্ট ২০২৫, ০৪: ২৭",
  "tags": ["চাঁদপুর", "চাঁদপুর সদর", "চট্টগ্রাম বিভাগ"],
  "body": "...",
  "word_count": 187
}
```

Empty lines are skipped. Invalid JSON lines are counted as failed rows and included in a small failure sample.

## Field Mapping

| JSONL field | Article field |
| --- | --- |
| `url` | `url` |
| `title` | `title` |
| `section` | `section` |
| `author` | `author` |
| `published_iso` | `published_at` |
| `published_text` | `published_text` |
| `tags` | `tags` |
| `body` | `body` |
| `word_count` | `word_count` |
| full row | `raw_payload` |

Additional defaults:

- `source_type = jsonl`
- `language = bn` unless explicitly provided
- `source` is inferred from `url` when absent

## Duplicate Handling

JSONL content hashes are computed from:

```text
url + title + body
```

Rows with a duplicate `content_hash` are skipped and reported as duplicates.

## Source Inference

Known domains are mapped to readable source names. For example:

```text
www.prothomalo.com -> Prothom Alo
```

Unknown domains use the hostname without `www.`.

## Why Metadata Helps Bengali Extraction

`section` and `tags` improve prefilter recall for Bengali news. For example, tags such as `পুলিশ`, `মামলা`, or `গ্রেপ্তার` can help route a row toward crime extraction.

The LLM prompt also receives `source`, `section`, `tags`, `published_at`, and `published_text`, but those fields are hints only. The extractor must not create an event unless the title/body clearly describe a target event.

## Import API

JSONL:

```bash
curl -X POST http://localhost:8000/articles/import \
  -H "Content-Type: application/json" \
  -d '{"file_path": "data/articles.jsonl", "file_type": "jsonl"}'
```

CSV:

```bash
curl -X POST http://localhost:8000/articles/import \
  -H "Content-Type: application/json" \
  -d '{"file_path": "data/articles.csv", "file_type": "csv"}'
```

Response:

```json
{
  "total_rows": 1000,
  "inserted": 990,
  "duplicates": 5,
  "failed": 5,
  "failed_rows_sample": []
}
```
