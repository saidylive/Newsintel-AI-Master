# %% [markdown]
# # 11 — Prepare Generic Sentence-Evidence Dataset (target-conditioned)
#
# **Purpose:** build a dataset for a *generic, target-conditioned* evidence
# selector. Instead of `sentence → evidence?`, every row is
# **`(target, candidate sentence) → evidence?`** — so one model serves news,
# reports, research papers, legal docs, RAG retrieval re-ranking, KG evidence
# linking, etc. The target can be an **EVENT**, an **ATTRIBUTE**, a **RELATION**,
# a **CLAIM** (FEVER) or a **QUESTION** (HotpotQA).
#
# **Sources (each optional — download failures are handled gracefully):**
#
# | Source | Target type | Signal |
# |---|---|---|
# | NewsIntel silver (Pass-2 parquets + `data/events`) | EVENT / ATTRIBUTE | evidence spans + attribute values |
# | Re-DocRED (`data/generic/public/re_docred`) | RELATION | relation evidence sentence ids |
# | FEVER (HF, best-effort) | CLAIM | claim ↔ gold-evidence sentence |
# | HotpotQA (HF) | QUESTION | question ↔ supporting facts |
#
# Negatives are **hard**: same document, sentences that *look* relevant
# (contain numbers / entities / locations) but don't support the target.
# Ratio **1 positive : 3 negatives**. Split is **by document, never by sentence**.

# %%
import json, os, random, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")
DATA_DIR = f"{REPO_DIR}/data/staging"       # NewsIntel silver + article bodies
LLM_DIR = f"{REPO_DIR}/data/llm_calls"

if REPO_DIR.startswith("/content/drive") and not Path(DRIVE_ROOT).exists():
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"Drive mount unavailable ({exc}); set NEWSINTEL_ROOT to a local path")

ROOT = Path(REPO_DIR)
PUBLIC = ROOT / "data" / "generic" / "public"
EVENTS = ROOT / "data" / "events"
PROCESSED = ROOT / "data" / "generic" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

CFG = {
    "neg_ratio": 3,               # hard negatives per positive
    "max_newsintel_events": None, # cap sources for a quick build (None = all)
    "max_redocred_docs": 1000,          # capped: Re-DocRED English pairs otherwise dominate (~76% of rows)
    "max_redocred_rels_per_doc": 5,     # …and cap relations/doc so dense docs don't explode
    "max_fever": 15000,
    "max_hotpot": 8000,
    "seed": 13,
}
random.seed(CFG["seed"])
print(CFG)

# binary label space (target_type is free-text input, not a class here)
label2id = {"not_evidence": 0, "evidence": 1}
id2label = {v: k for k, v in label2id.items()}
json.dump(label2id, open(PROCESSED / "label2id.json", "w"), indent=2)
json.dump(id2label, open(PROCESSED / "id2label.json", "w"), indent=2)

# %% [markdown]
# ## Shared helpers
#
# Reused across sources so every row is built identically. `split_sentences` is
# Bangla-danda aware (same as notebook 07); `has_signal` flags "hard" negatives.

# %%
def norm(s):
    return unicodedata.normalize("NFC", str(s))

SENT_SPLIT = re.compile(r"(?<=[।.!?])\s+")

def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(norm(text)) if len(s.strip()) >= 3]

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
NUM_RE = re.compile(r"[0-9" + BN_DIGITS + r"]")
CAP_RE = re.compile(r"\b[A-Z][a-z]+")          # proper-noun-ish (en)
BN_RE = re.compile(r"[ঀ-৿]")

def has_signal(sentence):
    """Hard-negative filter: sentence looks informative (number or entity)."""
    return bool(NUM_RE.search(sentence) or CAP_RE.search(sentence) or
                len(sentence.split()) >= 8)

def lang_of(text):
    return "bn" if BN_RE.search(text) else "en"

def contains_value(sentence, value):
    """True if a target value (number or string, Bangla-suffix tolerant) appears."""
    value = norm(str(value)).strip()
    if not value:
        return False
    if value in sentence:
        return True
    if value.isdigit() or all(c in BN_DIGITS for c in value):
        return bool(re.search(re.escape(value) + r"\b", sentence))
    return bool(re.search(re.escape(value) + r"[ঀ-৿]{0,3}", sentence))

def make_row(document_id, target_type, target, target_description, event_type,
             sentence, sentence_index, label, source):
    return {"document_id": str(document_id), "target_type": target_type,
            "target": str(target)[:200], "target_description": str(target_description)[:200],
            "event_type": event_type or "", "sentence": sentence[:1000],
            "sentence_index": int(sentence_index), "label": int(label),
            "language": lang_of(sentence), "source": source}

def sample_hard_negatives(all_sents, positive_idx, k):
    """k same-document sentences that carry signal but aren't positives."""
    cand = [(i, s) for i, s in enumerate(all_sents)
            if i not in positive_idx and has_signal(s)]
    random.shuffle(cand)
    if len(cand) < k:  # top up with any non-positive sentence
        extra = [(i, s) for i, s in enumerate(all_sents) if i not in positive_idx]
        random.shuffle(extra)
        cand += extra
    return cand[:k]

rows = []   # every source appends generic rows here

# %% [markdown]
# ## Source 1 — NewsIntel silver (EVENT + ATTRIBUTE targets)
#
# For each Pass-2 event: an **EVENT** target (`target = event_type`, description
# = the fields that event needs) whose positives are the evidence spans, plus
# one **ATTRIBUTE** target per populated field (deaths, location, vehicles, …)
# whose positive is the sentence carrying that value. Hard negatives are drawn
# from the same article.

# %%
import pandas as pd

def _sanitize(v):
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
    return v

def _flatten(rec):
    ev = rec.get("event")
    return {**rec, **ev} if isinstance(ev, dict) else rec

def event_evidence(event):
    out = []
    spans = event.get("evidence_spans")
    if isinstance(spans, list):
        out += [s.get("text", "") for s in spans if isinstance(s, dict)]
    for key in ("evidence_sentences", "evidence", "summary"):
        v = event.get(key)
        out += [s for s in v if isinstance(s, str)] if isinstance(v, list) else \
               ([v] if isinstance(v, str) else [])
    return [s for s in out if s.strip()]

# event_type → the attributes that event needs (the EVENT target description)
EVENT_NEEDS = {
    "accident": "location, death count, injury count, vehicles involved, date",
    "disaster": "disaster type, location, death count, affected people, date",
    "crime": "crime type, location, victims, arrests, date",
    "crop_report": "crop, production amount, location, season",
}
# attribute field → (canonical target, human description)
ATTR_DESC = {
    "location_text": ("location", "where the event happened"),
    "death_count": ("death_count", "number of people killed"),
    "injury_count": ("injury_count", "number of people injured"),
    "affected_count": ("affected_count", "number of people affected"),
    "displaced_count": ("displaced_count", "number of people displaced"),
    "vehicles_involved": ("vehicles", "vehicles involved in the event"),
    "crop_name": ("crop", "the crop referred to"),
    "production_amount": ("production_amount", "amount of crop produced"),
    "yield_value": ("production_amount", "amount of crop produced"),
    "crime_subtype": ("crime_type", "type of crime committed"),
    "disaster_subtype": ("disaster_type", "type of disaster"),
    "event_date_text": ("date", "when the event happened"),
}

def iter_newsintel_events():
    data_dir = Path(DATA_DIR)
    if data_dir.exists():
        for p in sorted(data_dir.glob("*.parquet")):
            name = p.stem.lower()
            if "dryrun" in name or not (name.startswith(("s05", "s06", "s07")) or "pass2" in name):
                continue
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            for _, r in df.iterrows():
                yield _flatten({k: _sanitize(v) for k, v in r.items()})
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

def _article_bodies():
    """article_id → full text, for drawing same-document negatives."""
    for pat in ("*02b_prefilter_results*.parquet", "*02_cleaned*.parquet"):
        p = sorted(Path(DATA_DIR).glob(pat)) if Path(DATA_DIR).exists() else []
        if p:
            df = pd.read_parquet(p[0], columns=["article_id", "title", "body"])
            return {r.article_id: f"{r.title or ''}\n{r.body or ''}".strip()
                    for r in df.itertuples(index=False)}
    return {}

def build_newsintel():
    bodies = _article_bodies()
    n_before = len(rows)
    events = list(iter_newsintel_events())
    if CFG["max_newsintel_events"]:
        events = events[: CFG["max_newsintel_events"]]
    for i, ev in enumerate(events):
        aid = ev.get("article_id") or f"newsintel_{i}"
        etype = str(ev.get("event_type", "")).lower()
        body = bodies.get(aid) or " ".join(event_evidence(ev))
        sents = split_sentences(body)
        if not sents:
            continue
        idx_of = {s: k for k, s in enumerate(sents)}

        def emit(target_type, target, desc, positive_sentences):
            pos_idx = set()
            for ps in positive_sentences:
                k = idx_of.get(ps)
                if k is None:  # evidence span isn't a clean sentence → nearest containing
                    k = next((j for j, s in enumerate(sents) if ps[:40] in s or s[:40] in ps), None)
                if k is not None:
                    pos_idx.add(k)
            for k in pos_idx:
                rows.append(make_row(aid, target_type, target, desc, etype,
                                     sents[k], k, 1, "newsintel"))
            for k, s in sample_hard_negatives(sents, pos_idx, len(pos_idx) * CFG["neg_ratio"]):
                rows.append(make_row(aid, target_type, target, desc, etype, s, k, 0, "newsintel"))

        # EVENT target
        emit("EVENT", etype or "event", EVENT_NEEDS.get(etype, "key facts of the event"),
             event_evidence(ev))
        # ATTRIBUTE targets — one per populated field, positive = value-bearing sentence
        for field, (tgt, desc) in ATTR_DESC.items():
            val = ev.get(field)
            for v in (val if isinstance(val, list) else [val]):
                if v is None or str(v).strip() in ("", "None"):
                    continue
                positives = [s for s in sents if contains_value(s, v)]
                if positives:
                    emit("ATTRIBUTE", tgt, desc, positives[:2])
                    break
    print(f"newsintel: +{len(rows) - n_before:,} rows from {len(events):,} events")

build_newsintel()

# %% [markdown]
# ## Robust HF loader (shared by the public sources)

# %%
def safe_load_dataset(path, config=None, split=None, **kw):
    from datasets import load_dataset
    for extra in ({}, {"trust_remote_code": True}):
        try:
            ds = load_dataset(path, config, split=split, **kw, **extra)
            print(f"loaded, {path}" + (f"/{config}" if config else ""))
            return ds
        except Exception as exc:
            last = exc
    print(f"UNAVAILABLE, {path}" + (f"/{config}" if config else "") + f" — {last}")
    return None

# %% [markdown]
# ## Source 2 — Re-DocRED (RELATION targets)
#
# Each annotated relation becomes a target `head ⟶ tail`; its evidence sentence
# ids are positives, other document sentences are negatives.

# %%
from datasets import load_from_disk

def build_redocred():
    path = PUBLIC / "re_docred"
    ds = None
    if path.exists():
        try:
            ds = load_from_disk(str(path))
        except Exception:
            ds = None
    ds = ds or safe_load_dataset("tonytan48/Re-DocRED")
    if ds is None:
        print("redocred: unavailable — skipped")
        return
    split = "train" if "train" in ds else next(iter(ds))
    n_before = len(rows)
    for di, doc in enumerate(list(ds[split])[: CFG["max_redocred_docs"]]):
        sents = [" ".join(toks) for toks in doc["sents"]]
        if not sents:
            continue
        labels = doc.get("labels", [])
        # normalise to a list of {h,t,r,evidence}
        if isinstance(labels, dict):
            labels = [{"h": h, "t": t, "r": r, "evidence": e}
                      for h, t, r, e in zip(labels.get("head", []), labels.get("tail", []),
                                            labels.get("relation_id", labels.get("relation_text", [])),
                                            labels.get("evidence", []))]
        rels_this_doc = 0
        for lab in labels:
            if rels_this_doc >= CFG["max_redocred_rels_per_doc"]:   # cap dense docs
                break
            try:
                h = doc["vertexSet"][lab["h"]][0]["name"]
                t = doc["vertexSet"][lab["t"]][0]["name"]
            except Exception:
                continue
            ev_ids = set(lab.get("evidence", []) or [])
            if not ev_ids:
                continue
            rels_this_doc += 1
            target = f"{h} ⟶ {t}"
            desc = str(lab.get("r", "relation"))
            doc_id = f"redocred_{di}"
            pos_idx = {i for i in ev_ids if 0 <= i < len(sents)}
            for k in pos_idx:
                rows.append(make_row(doc_id, "RELATION", target, desc, "", sents[k], k, 1, "redocred"))
            for k, s in sample_hard_negatives(sents, pos_idx, len(pos_idx) * CFG["neg_ratio"]):
                rows.append(make_row(doc_id, "RELATION", target, desc, "", s, k, 0, "redocred"))
    print(f"redocred: +{len(rows) - n_before:,} rows")

build_redocred()

# %% [markdown]
# ## Source 3 — FEVER (CLAIM targets, best-effort)
#
# Needs a FEVER variant that ships the gold-evidence *text* (the raw FEVER only
# stores wiki page+sentence ids). We try a couple; if none expose evidence text,
# skip gracefully.

# %%
def build_fever():
    n_before = len(rows)
    ds = (safe_load_dataset("copenlu/fever_gold_evidence", split="train")
          or safe_load_dataset("fever", "v1.0", split="train"))
    if ds is None:
        print("fever: unavailable — skipped")
        return
    cols = set(ds.column_names)
    claim_c = next((c for c in ("claim", "query") if c in cols), None)
    ev_c = next((c for c in ("evidence", "evidence_text", "gold_evidence", "context") if c in cols), None)
    lab_c = next((c for c in ("label", "verifiable") if c in cols), None)
    if not (claim_c and ev_c):
        print("fever: loaded but no evidence-text column — skipped")
        return
    for i, ex in enumerate(ds):
        if i >= CFG["max_fever"]:
            break
        claim = str(ex[claim_c]).strip()
        ev = ex[ev_c]
        ev_sents = ev if isinstance(ev, list) else [ev]
        ev_sents = [str(s).strip() for s in ev_sents if str(s).strip()]
        supports = str(ex.get(lab_c, "SUPPORTS")).upper().startswith(("SUP", "TRUE", "VERIF"))
        if not claim or not ev_sents:
            continue
        doc_id = f"fever_{i}"
        for k, s in enumerate(ev_sents):
            rows.append(make_row(doc_id, "CLAIM", claim, "claim to verify against evidence",
                                 "", s, k, 1 if supports else 0, "fever"))
    print(f"fever: +{len(rows) - n_before:,} rows")

build_fever()

# %% [markdown]
# ## Source 4 — HotpotQA (QUESTION targets)
#
# Supporting facts are positives; the distractor context sentences are the
# (naturally hard) negatives.

# %%
def build_hotpot():
    n_before = len(rows)
    ds = safe_load_dataset("hotpot_qa", "distractor", split="validation")
    if ds is None:
        print("hotpot: unavailable — skipped")
        return
    for i, ex in enumerate(ds):
        if i >= CFG["max_hotpot"]:
            break
        q = str(ex["question"]).strip()
        ctx = ex["context"]                       # {'title':[...], 'sentences':[[...]]}
        titles, sent_lists = ctx["title"], ctx["sentences"]
        sup = ex["supporting_facts"]              # {'title':[...], 'sent_id':[...]}
        sup_keys = set(zip(sup["title"], sup["sent_id"]))
        flat, pos_idx, k = [], set(), 0
        for title, slist in zip(titles, sent_lists):
            for sid, s in enumerate(slist):
                s = str(s).strip()
                if len(s) < 3:
                    continue
                if (title, sid) in sup_keys:
                    pos_idx.add(k)
                flat.append(s)
                k += 1
        doc_id = f"hotpot_{i}"
        for k in pos_idx:
            rows.append(make_row(doc_id, "QUESTION", q, "question to answer",
                                 "", flat[k], k, 1, "hotpot"))
        for k, s in sample_hard_negatives(flat, pos_idx, len(pos_idx) * CFG["neg_ratio"]):
            rows.append(make_row(doc_id, "QUESTION", q, "question to answer", "", s, k, 0, "hotpot"))
    print(f"hotpot: +{len(rows) - n_before:,} rows")

build_hotpot()

# %% [markdown]
# ## Split by document, save, statistics

# %%
assert rows, "no rows built — check that NewsIntel silver / public datasets are available"
by_doc = defaultdict(list)
for r in rows:
    by_doc[r["document_id"]].append(r)

docs = list(by_doc)
random.shuffle(docs)
n = len(docs)
doc_split = {"train": set(docs[: int(n * 0.8)]),
             "valid": set(docs[int(n * 0.8): int(n * 0.9)]),
             "test": set(docs[int(n * 0.9):])}

from tqdm.auto import tqdm

for name, dset in doc_split.items():
    out = PROCESSED / f"evidence_{name}.jsonl"
    with open(out, "w") as f:
        for d in tqdm(dset, desc=name):
            for r in by_doc[d]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    split_rows = [r for d in dset for r in by_doc[d]]
    pos = sum(r["label"] for r in split_rows)
    print(f"{name}: {len(split_rows):,} rows ({pos:,} pos / {len(split_rows)-pos:,} neg)  {len(dset):,} docs")

# %% [markdown]
# ## Inspection — distributions

# %%
pos = sum(r["label"] for r in rows)
print(f"total rows: {len(rows):,}  |  positives: {pos:,} ({100*pos/len(rows):.0f}%)  "
      f"negatives: {len(rows)-pos:,}  |  documents: {len(by_doc):,}")
print("by source:", dict(Counter(r["source"] for r in rows)))
print("by target_type:", dict(Counter(r["target_type"] for r in rows)))
print("by language:", dict(Counter(r["language"] for r in rows)))
print("\nsample rows:")
for r in random.sample(rows, min(3, len(rows))):
    print(f"  [{r['label']}] ({r['source']}/{r['target_type']}) target={r['target']!r} :: {r['sentence'][:80]!r}")
