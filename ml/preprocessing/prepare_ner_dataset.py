# %% [markdown]
# # 02 — Prepare Generic NER Dataset (unified BIO)
#
# **Purpose:** merge three label sources into one BIO-tagged dataset:
#
# 1. **Public** — WikiANN (+MultiCoNER if downloaded) mapped to our schema.
# 2. **Dictionary weak labels** — domain terms (vehicles, crops, disasters,
#    crimes) projected onto every sentence, with Bangla suffix handling
#    (সাভার**ে**, ট্রাক**ের**, ঢাকা**য়** …).
# 3. **NewsIntel silver labels** — your existing LLM event JSON converted to
#    BIO tags on evidence sentences (string-match projection).
#
# No manual annotation anywhere. Output: train/valid/test JSONL + label maps.

# %%
import json, os, random, re, unicodedata
from collections import Counter
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")
DATA_DIR = f"{REPO_DIR}/data/staging"      # existing pipeline parquets
LLM_DIR = f"{REPO_DIR}/data/llm_calls"

if REPO_DIR.startswith("/content/drive") and not Path(DRIVE_ROOT).exists():
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"Drive mount unavailable ({exc}); set NEWSINTEL_ROOT to a local path")

ROOT = Path(REPO_DIR)
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PUBLIC = ROOT / "data" / "generic" / "public"
EVENTS = ROOT / "data" / "events"          # optional extra LLM JSON drop-zone
PROCESSED = ROOT / "data" / "generic" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)
random.seed(13)

# %% [markdown]
# ## Unified label schema

# %%
ENTITY_TYPES = [
    "PERSON", "ORG", "LOCATION", "DATE", "NUMBER", "QUANTITY",
    "VEHICLE", "CROP", "DISASTER_TYPE", "CRIME_TYPE", "FACILITY",
]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}
print(f"{len(LABELS)} labels")

json.dump(label2id, open(PROCESSED / "ner_label2id.json", "w"), ensure_ascii=False, indent=2)
json.dump(id2label, open(PROCESSED / "ner_id2label.json", "w"), ensure_ascii=False, indent=2)

# %% [markdown]
# ## Source 1 — WikiANN (PER→PERSON, ORG→ORG, LOC→LOCATION)

# %%
from datasets import load_from_disk

WIKIANN_MAP = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOCATION"}

def convert_wikiann(ds_dir, lang):
    """WikiANN split → list of {tokens, tags, lang, source} in unified schema."""
    if not Path(ds_dir).exists():
        print(f"skip, wikiann_{lang} not downloaded (run notebook 01)")
        return []
    ds = load_from_disk(str(ds_dir))
    names = ds["train"].features["ner_tags"].feature.names  # e.g. B-PER, I-ORG …
    rows = []
    for split in ds:
        for ex in ds[split]:
            tags = []
            for t in ex["ner_tags"]:
                name = names[t]
                if name == "O":
                    tags.append("O")
                else:
                    prefix, etype = name.split("-", 1)
                    mapped = WIKIANN_MAP.get(etype)
                    tags.append(f"{prefix}-{mapped}" if mapped else "O")
            rows.append({"tokens": ex["tokens"], "tags": tags, "lang": lang,
                         "source": f"wikiann_{split}"})
    print(f"wikiann_{lang}: {len(rows):,} sentences")
    return rows

public_rows = convert_wikiann(PUBLIC / "wikiann_bn", "bn") + convert_wikiann(PUBLIC / "wikiann_en", "en")

# %% [markdown]
# ### MultiCoNER (optional, coarse mapping)

# %%
MULTICONER_MAP = {  # coarse-grain the v2 taxonomy into our schema
    "PER": "PERSON", "Person": "PERSON", "OtherPER": "PERSON", "Politician": "PERSON",
    "Artist": "PERSON", "Athlete": "PERSON", "Scientist": "PERSON", "SportsManager": "PERSON", "Cleric": "PERSON",
    "ORG": "ORG", "GRP": "ORG", "CORP": "ORG", "PublicCorp": "ORG", "PrivateCorp": "ORG",
    "AerospaceManufacturer": "ORG", "SportsGRP": "ORG", "CarManufacturer": "ORG", "ORG-Other": "ORG", "OtherCORP": "ORG",
    "LOC": "LOCATION", "Station": "FACILITY", "Facility": "FACILITY", "HumanSettlement": "LOCATION", "OtherLOC": "LOCATION",
    "Vehicle": "VEHICLE", "MedicalProcedure": None, "Disease": None,
}

def parse_conll(path):
    """MultiCoNER CoNLL → list of (tokens, raw_tags). Format: 'token _ _ TAG',
    '# id …' comment lines, blank line between sentences."""
    sentences, toks, tags = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# ") or not line.strip():
            if toks:
                sentences.append((toks, tags))
                toks, tags = [], []
            continue
        parts = line.split()
        if len(parts) >= 2:
            toks.append(parts[0])
            tags.append(parts[-1])
    if toks:
        sentences.append((toks, tags))
    return sentences

def convert_multiconer(ds_dir, lang):
    """Parse the .conll splits saved by notebook 01 and map to our schema."""
    conll_files = sorted(Path(ds_dir).glob("*.conll")) if Path(ds_dir).exists() else []
    if not conll_files:
        print(f"skip, multiconer_{lang} not downloaded (run notebook 01)")
        return []
    rows = []
    for f in conll_files:
        split = f.stem.split("_")[-1]  # bn_train → train
        for toks, raw_tags in parse_conll(f):
            tags = []
            for name in raw_tags:
                if name == "O" or "-" not in name:
                    tags.append("O")
                    continue
                prefix, etype = name.split("-", 1)
                mapped = MULTICONER_MAP.get(etype)
                tags.append(f"{prefix}-{mapped}" if mapped else "O")
            rows.append({"tokens": toks, "tags": tags, "lang": lang,
                         "source": f"multiconer_{split}"})
    print(f"multiconer_{lang}: {len(rows):,} sentences")
    return rows

public_rows += convert_multiconer(PUBLIC / "multiconer_bn", "bn")
public_rows += convert_multiconer(PUBLIC / "multiconer_en", "en")
print(f"public total: {len(public_rows):,}")

# %% [markdown]
# ## Source 2 — dictionary weak labels
#
# Domain dictionaries projected onto tokens. Bangla words carry case suffixes
# (সাভার→সাভারে, ট্রাক→ট্রাকের, ঢাকা→ঢাকায়), so a token matches if it *starts
# with* a dictionary entry and the remainder is a short (≤3 char) suffix.

# %%
WEAK_DICTS = {
    "VEHICLE": ["বাস", "ট্রাক", "মোটরসাইকেল", "প্রাইভেটকার", "অটোরিকশা",
                "car", "bus", "truck", "motorcycle"],
    "CROP": ["ধান", "আমন", "বোরো", "আউশ", "পাট", "গম", "আলু",
             "rice", "wheat", "jute", "potato"],
    "DISASTER_TYPE": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন",
                      "flood", "cyclone", "fire", "earthquake"],
    "CRIME_TYPE": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "প্রতারণা", "মাদক",
                   "murder", "theft", "robbery", "fraud", "drug"],
}
BANGLA_SUFFIX_MAX = 3  # ে, ের, য়, তে, কে …

def norm(s):
    return unicodedata.normalize("NFC", s)

def match_dict_token(token, entry):
    """True if token == entry, or token = entry + short Bangla suffix."""
    token, entry = norm(token.lower()), norm(entry.lower())
    if token == entry:
        return True
    return token.startswith(entry) and 0 < len(token) - len(entry) <= BANGLA_SUFFIX_MAX

def weak_label_tokens(tokens):
    """BIO tags from dictionaries; single-token entities only (dict terms are unigrams)."""
    tags = ["O"] * len(tokens)
    for i, tok in enumerate(tokens):
        for etype, entries in WEAK_DICTS.items():
            if any(match_dict_token(tok, e) for e in entries):
                tags[i] = f"B-{etype}"
                break
    return tags

assert weak_label_tokens(["সাভারে", "ট্রাকের", "ধাক্কায়"])[1] == "B-VEHICLE"
assert weak_label_tokens(["A", "bus", "crashed"])[1] == "B-VEHICLE"
print("weak-label smoke test ok")

# %% [markdown]
# ## Source 3 — NewsIntel LLM events → silver BIO
#
# Primary source: the repo's **pass-2 staging parquets**
# (`data/staging/s05*/s06*/s07*` — accident/disaster/crop/crime events the
# LLM already extracted). Secondary: any `.json`/`.jsonl` under `data/events/`.
# The converter is schema-tolerant: it looks for well-known field names and
# projects their values onto evidence sentences (or the summary) by string
# matching.

# %%
TOKEN_RE = re.compile(r"[ঀ-৿]+|[A-Za-z]+|\d+|[^\sA-Za-z\dঀ-৿]")

def tokenize(text):
    return TOKEN_RE.findall(norm(text))

# field name → entity type. Covers the staging Pass-2 schemas
# (AccidentEvent/DisasterEvent/CropReport/CrimeEvent) plus generic JSON names.
FIELD2TYPE = {
    "location": "LOCATION", "locations": "LOCATION", "district": "LOCATION",
    "upazila": "LOCATION", "place": "LOCATION", "location_text": "LOCATION",
    "vehicle": "VEHICLE", "vehicles": "VEHICLE", "vehicle_types": "VEHICLE",
    "vehicles_involved": "VEHICLE",
    "crop": "CROP", "crops": "CROP", "crop_name": "CROP",
    "disaster_type": "DISASTER_TYPE", "disaster_subtype": "DISASTER_TYPE",
    "crime_type": "CRIME_TYPE", "crime_subtype": "CRIME_TYPE",
    "person": "PERSON", "persons": "PERSON", "victims": "PERSON", "accused": "PERSON",
    "organization": "ORG", "organizations": "ORG", "org": "ORG",
    "date": "DATE", "event_date": "DATE", "event_date_text": "DATE",
    "deaths": "NUMBER", "death_count": "NUMBER", "injuries": "NUMBER",
    "injured_count": "NUMBER", "injury_count": "NUMBER", "missing_count": "NUMBER",
    "affected_count": "NUMBER", "displaced_count": "NUMBER",
    "arrested_count": "NUMBER", "victim_count": "NUMBER", "suspect_count": "NUMBER",
    "production_amount": "QUANTITY", "yield_value": "QUANTITY", "area_hectares": "QUANTITY",
}

def event_sentences(event):
    """Evidence sentences from any known schema: staging `evidence_spans[].text`,
    generic `evidence_sentences`, or summary/title fallbacks."""
    out = []
    spans = event.get("evidence_spans")
    if isinstance(spans, list):
        out += [s.get("text", "") for s in spans if isinstance(s, dict)]
    for key in ("evidence_sentences", "evidence", "evidence_sentence", "summary", "title"):
        v = event.get(key)
        if isinstance(v, list):
            out += [s for s in v if isinstance(s, str)]
        elif isinstance(v, str):
            out.append(v)
    return [s for s in out if s.strip()]

def _sanitize(v):
    """Parquet cell → plain Python, recursively (numpy arrays/scalars, nested
    dicts, embedded JSON strings, float counts like 116.0 → 116)."""
    if hasattr(v, "tolist"):
        v = v.tolist()
    elif hasattr(v, "item") and not isinstance(v, (dict, str)):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, dict):
        return {k: _sanitize(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_sanitize(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except Exception:
            pass
    return v

def _flatten(rec):
    """Hoist the nested 'event' dict (staging pass-2 rows) to the top level."""
    ev = rec.get("event")
    return {**rec, **ev} if isinstance(ev, dict) else rec

def iter_event_records():
    """LLM-extracted events: staging pass-2 parquets first, data/events JSON second."""
    data_dir = Path(DATA_DIR)
    if data_dir.exists():
        import pandas as pd
        for p in sorted(data_dir.glob("*.parquet")):
            name = p.stem.lower()
            if "dryrun" in name or not (name.startswith(("s05", "s06", "s07")) or "pass2" in name):
                continue
            try:
                df = pd.read_parquet(p)
            except Exception as exc:
                print(f"skip {p.name}: {exc}")
                continue
            for _, row in df.iterrows():
                yield _flatten({k: _sanitize(v) for k, v in row.items()})
    for p in sorted(EVENTS.glob("**/*")):
        if p.suffix == ".json":
            try:
                obj = json.loads(p.read_text())
                yield from (obj if isinstance(obj, list) else [obj])
            except Exception:
                pass
        elif p.suffix == ".jsonl":
            for line in p.read_text().splitlines():
                try:
                    yield json.loads(line)
                except Exception:
                    pass

def collect_values(event):
    """(entity_type, surface_string) pairs from a schema-tolerant walk."""
    out = []
    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                etype = FIELD2TYPE.get(k.lower())
                if etype:
                    for val in (v if isinstance(v, list) else [v]):
                        if isinstance(val, (str, int, float)) and str(val).strip():
                            out.append((etype, str(val).strip()))
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(event)
    return out

def project_bio(sentence, values):
    """Tag sentence tokens where a value's token sequence occurs (suffix-tolerant)."""
    tokens = tokenize(sentence)
    tags = ["O"] * len(tokens)
    for etype, value in values:
        vtoks = tokenize(value)
        if not vtoks:
            continue
        for i in range(len(tokens) - len(vtoks) + 1):
            if all(match_dict_token(tokens[i + j], vtoks[j]) for j in range(len(vtoks))):
                if all(t == "O" for t in tags[i:i + len(vtoks)]):
                    tags[i] = f"B-{etype}"
                    for j in range(1, len(vtoks)):
                        tags[i + j] = f"I-{etype}"
    return tokens, tags

def silver_rows_from_events():
    rows = []
    for event in iter_event_records():
        values = collect_values(event)
        if not values:
            continue
        for sent in event_sentences(event):
            tokens, tags = project_bio(sent, values)
            if tokens and any(t != "O" for t in tags):
                lang = "bn" if re.search(r"[ঀ-৿]", sent) else "en"
                rows.append({"tokens": tokens, "tags": tags, "lang": lang, "source": "newsintel_silver",
                             "article_id": str(event.get("article_id") or "")})
    return rows

has_parquet_events = Path(DATA_DIR).exists() and any(
    p.stem.lower().startswith(("s05", "s06", "s07")) or "pass2" in p.stem.lower()
    for p in Path(DATA_DIR).glob("*.parquet"))
if not has_parquet_events and not any(EVENTS.glob("**/*")):
    # TODO: sync the repo's data/staging/ to Drive — this is a placeholder sample
    sample = [{
        "event_type": "accident",
        "location": "সাভার",
        "vehicles": ["ট্রাক", "বাস"],
        "deaths": 3,
        "evidence_sentences": ["সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত হয়েছেন।",
                                "A truck collided with a bus in Savar, killing 3 people."],
    }]
    (EVENTS / "placeholder_sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2))
    print("TODO: no pass-2 parquets and data/events/ empty — wrote placeholder_sample.json")

silver_rows = silver_rows_from_events()
print(f"newsintel silver: {len(silver_rows):,} sentences")

# %% [markdown]
# ### Weak-label augmentation on silver sentences
#
# Dictionary labels fill entity types the LLM JSON may not mention explicitly.
# Silver tags win on conflict.

# %%
for row in silver_rows:
    weak = weak_label_tokens(row["tokens"])
    row["tags"] = [s if s != "O" else w for s, w in zip(row["tags"], weak)]

# also add weakly-labeled sentences from the cleaned staging articles, if present
def iter_article_texts(limit=2000):
    data_dir = Path(DATA_DIR)
    cleaned = sorted(data_dir.glob("*02_cleaned*.parquet")) if data_dir.exists() else []
    if cleaned:
        import pandas as pd
        df = pd.read_parquet(cleaned[0])
        col = next((c for c in ("text", "body", "content", "article_text") if c in df.columns), None)
        if col:
            df = df.head(limit).dropna(subset=[col])
            ids = df["article_id"] if "article_id" in df.columns else [""] * len(df)
            yield from zip(map(str, ids), df[col].astype(str))
            return
    for p in sorted((ROOT / "data" / "raw").glob("**/*")):  # legacy fallback
        if p.suffix == ".txt":
            yield "", p.read_text()
        elif p.suffix == ".jsonl":
            for line in p.read_text().splitlines()[:limit]:
                try:
                    yield "", json.loads(line).get("text", "")
                except Exception:
                    pass

weak_rows = []
for article_id, text in iter_article_texts():
    for sent in re.split(r"(?<=[।.!?])\s+", text):
        tokens = tokenize(sent)
        if not (3 <= len(tokens) <= 128):
            continue
        tags = weak_label_tokens(tokens)
        if any(t != "O" for t in tags):
            lang = "bn" if re.search(r"[ঀ-৿]", sent) else "en"
            weak_rows.append({"tokens": tokens, "tags": tags, "lang": lang, "source": "weak_dict",
                              "article_id": article_id})
weak_rows = weak_rows[:5000]  # cap so weak labels don't swamp real ones
print(f"weak-dict rows from articles: {len(weak_rows):,}")

# %% [markdown]
# ## Merge, split, save

# %%
from tqdm.auto import tqdm

all_rows = public_rows + silver_rows + weak_rows
random.shuffle(all_rows)
assert all_rows, "no NER rows at all — run notebook 01 first"

# sanity: every tag must be in the schema
for row in tqdm(all_rows, desc="validate"):
    assert len(row["tokens"]) == len(row["tags"])
    assert all(t in label2id for t in row["tags"]), row["tags"]

# NewsIntel rows follow their article's shared split; public rows are split by
# sentence hash. Sentences repeated across splits are then removed from the
# earlier ones.
from ml.common.runlog import backup_files
from ml.common.splits import (ArticleSplits, assign, normalize_text, purge_leaks,
                              record_id, write_split_manifest)

article_splits = ArticleSplits.load_or_build(ROOT)
sentence_key = lambda r: normalize_text(" ".join(r["tokens"]))
splits = {"train": [], "valid": [], "test": []}
for row in all_rows:
    row.setdefault("article_id", "")
    row["record_id"] = record_id(row["source"], row["article_id"], *row["tokens"], *row["tags"])
    split = (article_splits.split_of(row["article_id"]) if row["article_id"]
             else assign(sentence_key(row)))
    splits[split].append(row)
print("removed repeated sentences:", purge_leaks(splits, sentence_key))

backup_files(PROCESSED, ("ner_*.jsonl", "ner_split_manifest.json"))
for name, rows in splits.items():
    path = PROCESSED / f"ner_{name}.jsonl"
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows):,} → {path}")
write_split_manifest(PROCESSED, "ner",
                     {n: [r["record_id"] for r in rows] for n, rows in splits.items()},
                     {n: PROCESSED / f"ner_{n}.jsonl" for n in splits},
                     article_table_sha256=article_splits.manifest["table_sha256"])

# %% [markdown]
# ## Inspection — label & language distribution

# %%
import pandas as pd

tag_counts = Counter(t.split("-", 1)[1] for row in all_rows for t in row["tags"] if t != "O")
lang_counts = Counter(row["lang"] for row in all_rows)
src_counts = Counter(row["source"].split("_")[0] for row in all_rows)
print("entity mentions by type:", dict(tag_counts))
print("sentences by language:", dict(lang_counts))
print("sentences by source:", dict(src_counts))
pd.DataFrame(sorted(tag_counts.items(), key=lambda kv: -kv[1]), columns=["type", "mentions"])
