# Bengali Extraction

NewsIntel AI is Bengali-first for the initial extracted events pipeline. The goal is to handle Bengali news reports before expanding to broader multilingual coverage.

## Approach

The Bengali pipeline uses:

- Bengali text cleaning and digit normalization.
- Bengali keyword prefiltering before LLM extraction.
- Ollama structured extraction with a Bangla prompt for Bengali articles.
- Regex-based Bengali metric checks for deaths, injuries, and arrests.
- Bengali relative date resolution for `আজ`, `গতকাল`, and `পরশু`.
- Bangladesh location normalization using a small district alias seed.
- Pydantic validation and staging before final promotion.

## Supported Event Types

- `road_accident`
- `crime`
- `fire_disaster`
- `unknown`

`unknown` is allowed in extraction output but is not auto-promoted.

## Bengali Keyword Strategy

The prefilter uses Bengali keywords such as:

- Road accident: `সড়ক দুর্ঘটনা`, `সড়ক দুর্ঘটনা`, `দুর্ঘটনা`, `বাস`, `ট্রাক`, `মোটরসাইকেল`, `চাপা`, `সংঘর্ষ`, `নিহত`, `আহত`
- Crime: `হত্যা`, `খুন`, `লাশ উদ্ধার`, `ধর্ষণ`, `অপহরণ`, `ডাকাতি`, `চুরি`, `ছিনতাই`, `মাদক`, `গ্রেপ্তার`, `আটক`, `মামলা`, `পুলিশ`, `র‌্যাব`, `অস্ত্র`, `গুলি`
- Fire/disaster: `আগুন`, `অগ্নিকাণ্ড`, `দগ্ধ`, `পুড়ে`, `ফায়ার সার্ভিস`, `বিস্ফোরণ`, `ভবন ধস`, `বন্যা`, `ঘূর্ণিঝড়`, `ঝড়`

The keyword stage is only a recall-oriented prefilter. It does not create final data.

## Number, Date, And Location Normalization

Bengali digits are normalized:

```text
৩ জন নিহত -> 3 জন নিহত
```

Common Bengali number words are converted:

```text
তিনজন নিহত -> 3 জন নিহত
```

Relative dates are resolved from article `published_at`:

- `আজ`
- `গতকাল`
- `পরশু`

Location normalization currently supports a seed list for:

Dhaka, Gazipur, Narayanganj, Chattogram, Cumilla, Sylhet, Rajshahi, Khulna, Barishal, Rangpur.

The normalizer is intentionally small and can later load full district/upazila data from CSV.

## Ollama Setup

Install Ollama:

```text
https://ollama.com/download
```

Pull a model:

```bash
ollama pull qwen2.5:7b-instruct
```

Set backend `.env` values:

```bash
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct
```

The Ollama client uses a Bengali prompt when `article.language == "bn"` or Bengali characters are found in the title/body. Output schema keys remain English.

## Quality Review

Use the Bengali notebooks to:

1. Load and clean Bengali article CSVs.
2. Sample 20 articles.
3. Run Bengali keyword prefiltering.
4. Test Bengali number/date/location utilities.
5. Run single-article Ollama extraction.
6. Run batch Ollama extraction.
7. Review failed and needs-review rows.
8. Flatten extracted events and inspect metric aggregates.

## Limitations

- Bengali number word coverage is intentionally small.
- Location normalization uses a seed list, not full administrative data.
- Local LLMs may still produce invalid JSON or miss evidence sentences.
- Regex metric checks are conservative and will not cover every phrasing.
- Relative date resolution depends on a reliable `published_at`.

## Why Staging And Validation Are Required

Raw LLM output is never final data. The pipeline stores extraction output in staging, validates the Pydantic schema, applies Bengali regex checks and business rules, and only then promotes valid events.

This protects final event tables from hallucinated counts, malformed JSON, unsupported event types, weak location data, and low-confidence extraction.
