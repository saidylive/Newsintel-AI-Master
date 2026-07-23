# %% [markdown]
# # 06 — Knowledge Graph Builder & Entity Linking
#
# **Purpose:** turn triples from (a) your existing LLM event JSON and
# (b) predicted NER/RE outputs into a lightweight knowledge graph:
#
# - **NetworkX** graph first (simple, in-memory, no server needed)
# - **Entity linking**: alias normalization + Bangla↔English mapping +
#   location-hierarchy placeholder + (documented) Wikidata lookup hook
# - Exports: `kg_triples.csv`, `entities.csv`, `relations.csv`,
#   interactive `kg_graph.html`, and Neo4j-importable node/edge CSVs.

# %%
import json, os, re, unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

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
EVENTS = ROOT / "data" / "events"          # optional extra LLM JSON drop-zone
PUBLIC = ROOT / "data" / "generic" / "public"
KG_DIR = ROOT / "models" / "generic" / "kg"
ARTIFACTS = ROOT / "artifacts" / "generic"
for d in (KG_DIR, ARTIFACTS):
    d.mkdir(parents=True, exist_ok=True)

def norm(s):
    return unicodedata.normalize("NFC", str(s)).strip()

# %% [markdown]
# ## Gazetteers & alias tables
#
# Small built-in dictionaries; the Wikidata seed CSV from notebook 01 extends
# the location/org tables. Replace or extend freely — these are data, not code.

# %%
GAZETTEERS = {
    "locations": ["Dhaka", "Chattogram", "Chittagong", "Sylhet", "Rajshahi", "Khulna",
                  "Barishal", "Barisal", "Rangpur", "Mymensingh", "Savar", "Gazipur",
                  "Narayanganj", "Cox's Bazar", "ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী",
                  "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "সাভার", "গাজীপুর"],
    "vehicles": ["বাস", "ট্রাক", "মোটরসাইকেল", "প্রাইভেটকার", "অটোরিকশা",
                 "bus", "truck", "motorcycle", "car", "auto-rickshaw"],
    "crops": ["ধান", "আমন", "বোরো", "আউশ", "পাট", "গম", "আলু",
              "rice", "wheat", "jute", "potato", "paddy"],
    "crime_types": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "প্রতারণা", "মাদক",
                    "murder", "theft", "robbery", "rape", "fraud", "drug"],
    "disaster_types": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন",
                       "flood", "cyclone", "fire", "earthquake", "river erosion"],
    "organizations": ["Bangladesh Police", "RAB", "Fire Service", "BRTA",
                      "বাংলাদেশ পুলিশ", "র‍্যাব", "ফায়ার সার্ভিস"],
}

# alias → canonical (Bangla↔English + spelling variants). Canonical = English.
ALIASES = {
    "ঢাকা": "Dhaka", "চট্টগ্রাম": "Chattogram", "chittagong": "Chattogram",
    "সিলেট": "Sylhet", "রাজশাহী": "Rajshahi", "খুলনা": "Khulna",
    "বরিশাল": "Barishal", "barisal": "Barishal", "রংপুর": "Rangpur",
    "ময়মনসিংহ": "Mymensingh", "সাভার": "Savar", "গাজীপুর": "Gazipur",
    "বাস": "bus", "ট্রাক": "truck", "মোটরসাইকেল": "motorcycle",
    "প্রাইভেটকার": "car", "অটোরিকশা": "auto-rickshaw",
    "ধান": "rice", "paddy": "rice", "আমন": "aman rice", "বোরো": "boro rice",
    "আউশ": "aus rice", "পাট": "jute", "গম": "wheat", "আলু": "potato",
    "বন্যা": "flood", "ঘূর্ণিঝড়": "cyclone", "অগ্নিকাণ্ড": "fire",
    "ভূমিকম্প": "earthquake", "নদীভাঙন": "river erosion",
    "হত্যা": "murder", "চুরি": "theft", "ডাকাতি": "robbery", "ধর্ষণ": "rape",
    "প্রতারণা": "fraud", "মাদক": "drug",
    "বাংলাদেশ পুলিশ": "Bangladesh Police", "র‍্যাব": "RAB", "ফায়ার সার্ভিস": "Fire Service",
}

# location hierarchy placeholder — upazila/city → district/division
# TODO: replace with a real GeoNames/BBS admin hierarchy (see newsintel_staging/geo)
LOCATION_PARENT = {
    "Savar": "Dhaka", "Gazipur": "Dhaka", "Narayanganj": "Dhaka",
    "Cox's Bazar": "Chattogram",
}

# merge Wikidata seed from notebook 01, if present
wikidata_csv = PUBLIC / "wikidata_entities.csv"
if wikidata_csv.exists():
    for _, row in pd.read_csv(wikidata_csv).iterrows():
        ALIASES.setdefault(norm(row["alias"]), norm(row["name"]))
    print(f"merged {wikidata_csv.name} into alias table ({len(ALIASES)} aliases)")

BANGLA_SUFFIXES = ["ের", "তে", "কে", "ে", "য়", "র"]  # longest first

def link_entity(surface):
    """Normalize a surface form → canonical entity name (entity linking, level 1).

    Steps: NFC-normalize → alias lookup → Bangla suffix strip + retry.
    TODO (level 2): plug a Wikidata search API call here for unseen entities.
    """
    s = norm(surface)
    for cand in (s, s.lower()):
        if cand in ALIASES:
            return ALIASES[cand]
    for suf in sorted(BANGLA_SUFFIXES, key=len, reverse=True):
        if s.endswith(suf) and len(s) - len(suf) >= 2:
            stripped = s[: -len(suf)]
            if stripped in ALIASES:
                return ALIASES[stripped]
    return s

assert link_entity("ঢাকায়") == "Dhaka" and link_entity("ট্রাকের") == "truck"
print("entity-linking smoke test ok")

# %% [markdown]
# ## Triples from your existing LLM event JSON
#
# Reuses the field→relation mapping from notebook 04. Each event becomes a
# node (`event:<id>`); its attributes become linked entities.

# %%
FIELD2REL = {  # covers staging Pass-2 field names plus generic JSON names
    "location": ("OCCURRED_IN", "LOCATION"), "locations": ("OCCURRED_IN", "LOCATION"),
    "district": ("OCCURRED_IN", "LOCATION"), "location_text": ("OCCURRED_IN", "LOCATION"),
    "date": ("OCCURRED_ON", "DATE"), "event_date_text": ("OCCURRED_ON", "DATE"),
    "vehicles": ("INVOLVES_VEHICLE", "VEHICLE"), "vehicle": ("INVOLVES_VEHICLE", "VEHICLE"),
    "vehicles_involved": ("INVOLVES_VEHICLE", "VEHICLE"),
    "deaths": ("HAS_DEATH_COUNT", "NUMBER"), "death_count": ("HAS_DEATH_COUNT", "NUMBER"),
    "injuries": ("HAS_INJURY_COUNT", "NUMBER"), "injured_count": ("HAS_INJURY_COUNT", "NUMBER"),
    "injury_count": ("HAS_INJURY_COUNT", "NUMBER"),
    "affected_count": ("HAS_AFFECTED_COUNT", "NUMBER"),
    "displaced_count": ("HAS_AFFECTED_COUNT", "NUMBER"),
    "crop": ("HAS_CROP", "CROP"), "crops": ("HAS_CROP", "CROP"), "crop_name": ("HAS_CROP", "CROP"),
    "production_amount": ("HAS_PRODUCTION_AMOUNT", "QUANTITY"),
    "yield_value": ("HAS_PRODUCTION_AMOUNT", "QUANTITY"),
    "crime_type": ("HAS_CRIME_TYPE", "CRIME_TYPE"), "crime_subtype": ("HAS_CRIME_TYPE", "CRIME_TYPE"),
    "disaster_type": ("HAS_DISASTER_TYPE", "DISASTER_TYPE"),
    "disaster_subtype": ("HAS_DISASTER_TYPE", "DISASTER_TYPE"),
    "persons": ("INVOLVES_PERSON", "PERSON"), "victims": ("INVOLVES_PERSON", "PERSON"),
    "organizations": ("INVOLVES_ORG", "ORG"),
}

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

def iter_json_records(events_dir):
    """(record_id, event) pairs from .json/.jsonl files under a directory."""
    for p in sorted(Path(events_dir).glob("**/*")):
        if p.suffix == ".json":
            try:
                obj = json.loads(p.read_text())
                yield from ((p.stem, e) for e in (obj if isinstance(obj, list) else [obj]))
            except Exception:
                pass
        elif p.suffix == ".jsonl":
            for i, line in enumerate(p.read_text().splitlines()):
                try:
                    yield (f"{p.stem}:{i}", json.loads(line))
                except Exception:
                    pass

def iter_event_records():
    """LLM-extracted events: staging pass-2 parquets first, data/events JSON second."""
    data_dir = Path(DATA_DIR)
    if data_dir.exists():
        for p in sorted(data_dir.glob("*.parquet")):
            name = p.stem.lower()
            if "dryrun" in name or not (name.startswith(("s05", "s06", "s07")) or "pass2" in name):
                continue
            try:
                df = pd.read_parquet(p)
            except Exception as exc:
                print(f"skip {p.name}: {exc}")
                continue
            for i, row in df.iterrows():
                yield (f"{p.stem}:{i}", _flatten({k: _sanitize(v) for k, v in row.items()}))
    yield from iter_json_records(EVENTS)

def triples_from_events():
    triples = []
    for i, (article_id, event) in enumerate(iter_event_records()):
        event_id = event.get("event_id") or f"event:{article_id}:{i}"
        etype = str(event.get("event_type", "event"))
        sents = event_sentences(event)
        evidence = sents[0] if sents else ""
        triples.append((event_id, "IS_A", etype, 1.0, article_id, evidence, "EVENT", "EVENT_TYPE"))
        for field, value in event.items():
            spec = FIELD2REL.get(str(field).lower())
            if not spec:
                continue
            rel, tail_type = spec
            for val in (value if isinstance(value, list) else [value]):
                if val is None or str(val).strip() == "":
                    continue
                obj = link_entity(val) if tail_type not in ("NUMBER", "QUANTITY", "DATE") else norm(val)
                triples.append((event_id, rel, obj, 0.9, article_id, evidence, "EVENT", tail_type))
    return triples

triples = triples_from_events()
print(f"triples from LLM events (staging parquets + JSON): {len(triples):,}")

# %% [markdown]
# ## Triples from predicted NER/RE outputs (if notebook 07 has run)
#
# Notebook 07 writes `artifacts/sample_extracted_events.jsonl` in the same
# generic schema, so the same converter applies. On first run this is empty —
# that's fine.

# %%
pred_file = ARTIFACTS / "sample_extracted_events.jsonl"
if pred_file.exists():
    before = len(triples)
    for aid, event in iter_json_records(ARTIFACTS):
        for rel_row in event.get("relations", []):
            try:
                h, r, t = rel_row["head"], rel_row["relation"], rel_row["tail"]
                conf = float(rel_row.get("score", 0.5))
                ev = (event.get("evidence_sentences") or [""])[0]
                triples.append((norm(h), r, link_entity(t), conf,
                                event.get("event_id", aid), ev, "EVENT", "ENTITY"))
            except Exception:
                continue
    print(f"added {len(triples) - before:,} triples from model predictions")
else:
    print("no model predictions yet — run notebook 07, then re-run this cell to enrich the KG")

# %% [markdown]
# ## Location hierarchy edges

# %%
known_locs = {t[2] for t in triples if t[7] == "LOCATION"}
for child, parent in LOCATION_PARENT.items():
    if child in known_locs:
        triples.append((child, "LOCATED_IN", parent, 1.0, "gazetteer", "", "LOCATION", "LOCATION"))
print(f"total triples: {len(triples):,}")

# %% [markdown]
# ## Build the NetworkX graph + save CSVs

# %%
import networkx as nx

COLS = ["subject", "predicate", "object", "confidence", "source_article_id",
        "evidence", "subject_type", "object_type"]
tri_df = pd.DataFrame(triples, columns=COLS).drop_duplicates(subset=["subject", "predicate", "object"])
tri_df.to_csv(KG_DIR / "kg_triples.csv", index=False)

G = nx.MultiDiGraph()
for _, r in tri_df.iterrows():
    G.add_node(r.subject, type=r.subject_type)
    G.add_node(r.object, type=r.object_type)
    G.add_edge(r.subject, r.object, relation=r.predicate, confidence=r.confidence,
               article=r.source_article_id)

entities = pd.DataFrame(
    [{"entity": n, "type": d.get("type", ""), "degree": G.degree(n)} for n, d in G.nodes(data=True)]
).sort_values("degree", ascending=False)
relations = (tri_df.groupby("predicate").size().reset_index(name="count")
             .sort_values("count", ascending=False))
entities.to_csv(KG_DIR / "entities.csv", index=False)
relations.to_csv(KG_DIR / "relations.csv", index=False)
print(f"graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
print(relations.to_string(index=False))

# %% [markdown]
# ## Interactive visualization (pyvis)

# %%
from pyvis.network import Network

net = Network(height="700px", width="100%", directed=True, notebook=False, cdn_resources="in_line")
TYPE_COLOR = {"EVENT": "#e74c3c", "LOCATION": "#3498db", "VEHICLE": "#f39c12",
              "CROP": "#2ecc71", "CRIME_TYPE": "#8e44ad", "DISASTER_TYPE": "#e67e22",
              "PERSON": "#1abc9c", "ORG": "#34495e"}
for n, d in list(G.nodes(data=True))[:300]:  # cap for browser sanity
    net.add_node(n, label=str(n)[:30], color=TYPE_COLOR.get(d.get("type"), "#95a5a6"),
                 title=f"{n} ({d.get('type')})")
added = set(net.get_nodes())
for u, v, d in G.edges(data=True):
    if u in added and v in added:
        net.add_edge(u, v, label=d["relation"], title=f"conf={d['confidence']}")
net.write_html(str(ARTIFACTS / "kg_graph.html"))
print("interactive graph →", ARTIFACTS / "kg_graph.html")

# %% [markdown]
# ## Optional — Neo4j export
#
# Import with:
# ```cypher
# LOAD CSV WITH HEADERS FROM 'file:///neo4j_nodes.csv' AS row
# MERGE (n:Entity {name: row.entity}) SET n.type = row.type;
# LOAD CSV WITH HEADERS FROM 'file:///neo4j_edges.csv' AS row
# MATCH (a:Entity {name: row.subject}), (b:Entity {name: row.object})
# MERGE (a)-[r:REL {type: row.predicate}]->(b) SET r.confidence = toFloat(row.confidence);
# ```

# %%
entities.rename(columns={"entity": "entity"}).to_csv(KG_DIR / "neo4j_nodes.csv", index=False)
tri_df[["subject", "predicate", "object", "confidence"]].to_csv(KG_DIR / "neo4j_edges.csv", index=False)
print("Neo4j CSVs →", KG_DIR)

# %% [markdown]
# ## Sanity checks

# %%
assert len(tri_df) > 0, "empty KG — check data/events/"
assert (tri_df.confidence.between(0, 1)).all()
print(f"OK — {len(tri_df):,} unique triples, top entity: {entities.iloc[0].entity!r}")
