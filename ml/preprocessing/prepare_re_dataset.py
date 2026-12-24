# %% [markdown]
# # 04 — Prepare Relation Extraction Dataset
#
# **Purpose:** build a sentence-level pair-classification RE dataset from
# two sources, mapped into one simplified relation schema:
#
# 1. **DocRED / Re-DocRED** — Wikidata relations mapped onto our labels
#    (only a subset maps cleanly; the rest are skipped).
# 2. **NewsIntel LLM JSON** — silver triples like
#    `event → OCCURRED_IN → location`, `event → HAS_DEATH_COUNT → number`.
#
# Negatives: 1 positive : 2 `NO_RELATION` from co-occurring entity pairs.
# Input format for the model: `marked_text` with `[E1] head [/E1]` /
# `[E2] tail [/E2]` markers.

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
# ## Relation schema

# %%
RELATIONS = [
    "NO_RELATION",
    "OCCURRED_IN", "OCCURRED_ON",
    "INVOLVES_PERSON", "INVOLVES_ORG", "INVOLVES_VEHICLE",
    "HAS_DEATH_COUNT", "HAS_INJURY_COUNT", "HAS_DAMAGE_COUNT", "HAS_AFFECTED_COUNT",
    "HAS_CROP", "HAS_PRODUCTION_AMOUNT", "HAS_CRIME_TYPE", "HAS_DISASTER_TYPE",
    "ARRESTED_BY", "REPORTED_BY", "LOCATED_IN", "PART_OF", "ALIAS_OF",
]
rel2id = {r: i for i, r in enumerate(RELATIONS)}
id2rel = {i: r for r, i in rel2id.items()}
json.dump(rel2id, open(PROCESSED / "re_label2id.json", "w"), indent=2)
json.dump(id2rel, open(PROCESSED / "re_id2label.json", "w"), indent=2)
print(f"{len(RELATIONS)} relations")

def make_row(text, head, tail, head_type, tail_type, relation, source):
    """One pair-classification row with [E1]/[E2] entity markers."""
    hi = text.find(head)
    ti = text.find(tail)
    if hi < 0 or ti < 0 or head == tail:
        return None
    # mark the later span first so earlier offsets stay valid
    spans = sorted([(hi, len(head), "E1"), (ti, len(tail), "E2")], reverse=True)
    marked = text
    for start, length, tag in spans:
        marked = marked[:start] + f"[{tag}] " + marked[start:start + length] + f" [/{tag}]" + marked[start + length:]
    return {"text": text, "head_text": head, "tail_text": tail,
            "head_type": head_type, "tail_type": tail_type,
            "relation": relation, "marked_text": marked, "source": source}

# %% [markdown]
# ## Source 1 — DocRED → simplified schema
#
# DocRED annotates Wikidata properties; we keep only those with a clean
# equivalent in our schema. Evidence sentences give us sentence-level text.

# %%
from datasets import load_from_disk

DOCRED_MAP = {  # Wikidata property name (lowercased) → our relation
    "country": "LOCATED_IN",
    "located in the administrative territorial entity": "LOCATED_IN",
    "contains administrative territorial entity": None,  # inverse — skip
    "headquarters location": "LOCATED_IN",
    "place of birth": "LOCATED_IN",
    "place of death": "LOCATED_IN",
    "part of": "PART_OF",
    "member of": "PART_OF",
    "subsidiary": "PART_OF",
    "employer": "INVOLVES_ORG",
    "owned by": "INVOLVES_ORG",
    "operator": "INVOLVES_ORG",
    "point in time": "OCCURRED_ON",
    "inception": "OCCURRED_ON",
    "date of birth": "OCCURRED_ON",
    "publisher": "REPORTED_BY",
}
DOCRED_TYPE = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOCATION", "TIME": "DATE",
               "NUM": "NUMBER", "MISC": "OTHER"}

def convert_docred(ds_dir, max_docs=3000):
    path = Path(ds_dir)
    if not path.exists():
        print(f"skip, {path.name} not downloaded")
        return []
    ds = load_from_disk(str(path))
    split = "train_annotated" if "train_annotated" in ds else next(iter(ds))
    rows = []
    for doc in list(ds[split])[:max_docs]:
        sents = [" ".join(toks) for toks in doc["sents"]]
        # vertexSet[i] = list of mentions for entity i
        def mention(idx):
            m = doc["vertexSet"][idx][0]
            return m["name"], DOCRED_TYPE.get(m["type"], "OTHER"), m["sent_id"]
        labels = doc.get("labels", {})
        heads = labels.get("head", [])
        for head_i, tail_i, rel_name, evidence in zip(
                heads, labels.get("tail", []), labels.get("relation_text", []),
                labels.get("evidence", [[]] * len(heads))):
            mapped = DOCRED_MAP.get(str(rel_name).lower())
            if not mapped:
                continue
            h_name, h_type, h_sent = mention(head_i)
            t_name, t_type, t_sent = mention(tail_i)
            sent_ids = list(evidence) or sorted({h_sent, t_sent})
            text = " ".join(sents[i] for i in sent_ids if 0 <= i < len(sents))
            row = make_row(text, h_name, t_name, h_type, t_type, mapped, "docred")
            if row:
                rows.append(row)
    print(f"docred: {len(rows):,} positive pairs")
    return rows

docred_rows = convert_docred(PUBLIC / "docred") or convert_docred(PUBLIC / "re_docred")

# %% [markdown]
# ## Source 2 — NewsIntel JSON → silver triples
#
# The *event trigger* (event-type keyword or title fragment found in the
# evidence sentence) acts as the head entity for event-centric relations.

# %%
TOKEN_RE = re.compile(r"[ঀ-৿]+|[A-Za-z]+|\d+")

def norm(s):
    return unicodedata.normalize("NFC", str(s))

# field name → (relation, tail entity type). Covers the staging Pass-2
# schemas (location_text, vehicles_involved, *_count …) plus generic names.
FIELD2REL = {
    "location": ("OCCURRED_IN", "LOCATION"), "locations": ("OCCURRED_IN", "LOCATION"),
    "district": ("OCCURRED_IN", "LOCATION"), "place": ("OCCURRED_IN", "LOCATION"),
    "location_text": ("OCCURRED_IN", "LOCATION"),
    "date": ("OCCURRED_ON", "DATE"), "event_date": ("OCCURRED_ON", "DATE"),
    "event_date_text": ("OCCURRED_ON", "DATE"),
    "vehicle": ("INVOLVES_VEHICLE", "VEHICLE"), "vehicles": ("INVOLVES_VEHICLE", "VEHICLE"),
    "vehicle_types": ("INVOLVES_VEHICLE", "VEHICLE"),
    "vehicles_involved": ("INVOLVES_VEHICLE", "VEHICLE"),
    "deaths": ("HAS_DEATH_COUNT", "NUMBER"), "death_count": ("HAS_DEATH_COUNT", "NUMBER"),
    "injuries": ("HAS_INJURY_COUNT", "NUMBER"), "injured_count": ("HAS_INJURY_COUNT", "NUMBER"),
    "injury_count": ("HAS_INJURY_COUNT", "NUMBER"),
    "damaged_count": ("HAS_DAMAGE_COUNT", "NUMBER"), "affected_count": ("HAS_AFFECTED_COUNT", "NUMBER"),
    "displaced_count": ("HAS_AFFECTED_COUNT", "NUMBER"),
    "crop": ("HAS_CROP", "CROP"), "crops": ("HAS_CROP", "CROP"), "crop_name": ("HAS_CROP", "CROP"),
    "production_amount": ("HAS_PRODUCTION_AMOUNT", "QUANTITY"),
    "yield_value": ("HAS_PRODUCTION_AMOUNT", "QUANTITY"),
    "crime_type": ("HAS_CRIME_TYPE", "CRIME_TYPE"), "crime_subtype": ("HAS_CRIME_TYPE", "CRIME_TYPE"),
    "disaster_type": ("HAS_DISASTER_TYPE", "DISASTER_TYPE"),
    "disaster_subtype": ("HAS_DISASTER_TYPE", "DISASTER_TYPE"),
    "persons": ("INVOLVES_PERSON", "PERSON"), "victims": ("INVOLVES_PERSON", "PERSON"),
    "organizations": ("INVOLVES_ORG", "ORG"),
    "arrested_by": ("ARRESTED_BY", "ORG"), "reported_by": ("REPORTED_BY", "ORG"),
}
EVENT_TRIGGERS = {  # event_type → trigger words to look for in the sentence
    "accident": ["সংঘর্ষ", "দুর্ঘটনা", "ধাক্কা", "accident", "collision", "crash"],
    "disaster": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "flood", "cyclone", "fire", "earthquake"],
    "crime": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "গ্রেপ্তার", "murder", "theft", "robbery", "arrest"],
    "crop_report": ["উৎপাদন", "ফলন", "আবাদ", "production", "harvest", "yield"],
}

def find_trigger(sentence, event_type):
    for trig in EVENT_TRIGGERS.get(event_type, []):
        m = re.search(re.escape(trig) + r"[^\s।,.!?]*", sentence)
        if m:
            return m.group(0)
    return None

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

def value_in_sentence(sentence, value):
    """Locate value in sentence (exact, or Bangla suffix-tolerant); return surface form."""
    value = norm(value).strip()
    if value in sentence:
        return value
    m = re.search(re.escape(value) + r"[ঀ-৿]{0,3}", sentence)
    return m.group(0) if m else None

def event_sentences(event):
    """Evidence sentences from any known schema: staging `evidence_spans[].text`,
    generic `evidence_sentences`, or summary fallback."""
    out = []
    spans = event.get("evidence_spans")
    if isinstance(spans, list):
        out += [s.get("text", "") for s in spans if isinstance(s, dict)]
    for key in ("evidence_sentences", "evidence", "summary"):
        v = event.get(key)
        if isinstance(v, list):
            out += [s for s in v if isinstance(s, str)]
        elif isinstance(v, str):
            out.append(v)
    return [s for s in out if s.strip()]

def silver_re_rows():
    rows = []
    for event in iter_event_records():
        etype = str(event.get("event_type", "")).lower()
        for sent in event_sentences(event):
            sent = norm(sent)
            trigger = find_trigger(sent, etype)
            if not trigger:
                continue
            for field, value in event.items():
                spec = FIELD2REL.get(field.lower())
                if not spec:
                    continue
                relation, tail_type = spec
                for val in (value if isinstance(value, list) else [value]):
                    surface = value_in_sentence(sent, val) if val is not None else None
                    if surface:
                        row = make_row(sent, trigger, surface, "EVENT", tail_type,
                                       relation, "newsintel_silver")
                        if row:
                            row["article_id"] = str(event.get("article_id") or "")
                            rows.append(row)
    return rows

silver_rows = silver_re_rows()
print(f"newsintel silver: {len(silver_rows):,} positive pairs "
      f"(sources: data/staging pass-2 parquets + data/events JSON)")

# %% [markdown]
# ## Negative sampling — 1 positive : 2 NO_RELATION
#
# Negatives come from the *same sentences*: entity pairs that co-occur but
# have no annotated relation (swapped pairs + cross-pairing of mentions).

# %%
positives = docred_rows + silver_rows
assert positives, "no positive RE pairs — check notebooks 01/02 outputs"

def sample_negatives(positives, ratio=2):
    by_text = {}
    for r in positives:
        by_text.setdefault(r["text"], []).append(r)
    pos_keys = {(r["text"], r["head_text"], r["tail_text"]) for r in positives}
    article_of = {r["text"]: r["article_id"] for r in positives if r.get("article_id")}
    negatives = []
    for text, rows in by_text.items():
        # mentions seen in this text
        mentions = list({(r["head_text"], r["head_type"]) for r in rows} |
                        {(r["tail_text"], r["tail_type"]) for r in rows})
        candidates = [(h, t) for h in mentions for t in mentions if h != t]
        random.shuffle(candidates)
        want = len(rows) * ratio  # per-sentence cap keeps negatives near the positives
        taken = 0
        for (h_txt, h_ty), (t_txt, t_ty) in candidates:
            if taken >= want:
                break
            if (text, h_txt, t_txt) in pos_keys:
                continue
            row = make_row(text, h_txt, t_txt, h_ty, t_ty, "NO_RELATION", "negative")
            if row:
                row["article_id"] = article_of.get(text, "")
                negatives.append(row)
                taken += 1
    random.shuffle(negatives)
    return negatives[: len(positives) * ratio]

negatives = sample_negatives(positives, ratio=2)
print(f"positives {len(positives):,}, negatives {len(negatives):,}")

# %% [markdown]
# ## Split & save

# %%
all_rows = positives + negatives
random.shuffle(all_rows)
# NewsIntel pairs follow their article's shared split; public pairs are split by
# sentence hash, so every pair from one sentence stays together.
from ml.common.runlog import backup_files
from ml.common.splits import (ArticleSplits, assign, normalize_text, purge_leaks,
                              record_id, write_split_manifest)

article_splits = ArticleSplits.load_or_build(ROOT)
sentence_key = lambda r: normalize_text(r["text"])
splits = {"train": [], "valid": [], "test": []}
for row in all_rows:
    row.setdefault("article_id", "")
    row["record_id"] = record_id(row["source"], row["article_id"], row["marked_text"], row["relation"])
    split = (article_splits.split_of(row["article_id"]) if row["article_id"]
             else assign(sentence_key(row)))
    splits[split].append(row)
print("removed repeated sentences:", purge_leaks(splits, sentence_key))

backup_files(PROCESSED, ("re_*.jsonl", "re_split_manifest.json"))
for name, rows in splits.items():
    path = PROCESSED / f"re_{name}.jsonl"
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows):,} → {path}")
write_split_manifest(PROCESSED, "re",
                     {n: [r["record_id"] for r in rows] for n, rows in splits.items()},
                     {n: PROCESSED / f"re_{n}.jsonl" for n in splits},
                     article_table_sha256=article_splits.manifest["table_sha256"])

# %% [markdown]
# ## Inspection

# %%
import pandas as pd

dist = Counter(r["relation"] for r in all_rows)
df = pd.DataFrame(sorted(dist.items(), key=lambda kv: -kv[1]), columns=["relation", "count"])
print(df.to_string(index=False))
print("\nsample marked_text:")
for r in random.sample(positives, min(3, len(positives))):
    print(f"  [{r['relation']}] {r['marked_text'][:160]}")
