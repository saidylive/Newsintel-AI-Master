# %% [markdown]
# # 07 — Generic JSON Extraction Pipeline (end-to-end, no LLM)
#
# **Purpose:** the production path. Chain everything trained so far:
#
# ```
# article text → sentence split → NER → candidate pairs
#              → rule-based RE → RE model → KG validation → generic event JSON
# ```
#
# Event-specific attributes come from a **config dict (YAML-style)**, so a new
# event type means a new config entry — not new code.

# %%
import json, os, re, unicodedata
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
NER_DIR = ROOT / "models" / "generic" / "ner" / "xlmr_generic_ner"
RE_DIR = ROOT / "models" / "generic" / "re" / "xlmr_generic_re"
ARTIFACTS = ROOT / "artifacts" / "generic"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

def norm(s):
    return unicodedata.normalize("NFC", str(s))

# %% [markdown]
# ## Event-type schema config
#
# Editable without touching pipeline code. Each event type declares its
# trigger words, which relations map into which attribute, and which entity
# types are expected. Save as YAML if you prefer — the structure is identical.

# %%
EVENT_SCHEMA = {
    "accident": {
        "triggers": ["সংঘর্ষ", "দুর্ঘটনা", "ধাক্কা", "নিহত", "accident", "collision", "crash"],
        "attributes": {"deaths": "HAS_DEATH_COUNT", "injuries": "HAS_INJURY_COUNT",
                       "vehicles": "INVOLVES_VEHICLE"},
    },
    "crime": {
        "triggers": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "গ্রেপ্তার", "মাদক",
                     "murder", "theft", "robbery", "arrest", "rape"],
        "attributes": {"crime_type": "HAS_CRIME_TYPE", "arrested_by": "ARRESTED_BY",
                       "deaths": "HAS_DEATH_COUNT"},
    },
    "disaster": {
        "triggers": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন",
                     "flood", "cyclone", "fire", "earthquake"],
        "attributes": {"disaster_type": "HAS_DISASTER_TYPE", "deaths": "HAS_DEATH_COUNT",
                       "affected": "HAS_AFFECTED_COUNT", "damaged": "HAS_DAMAGE_COUNT"},
    },
    "crop_report": {
        "triggers": ["উৎপাদন", "ফলন", "আবাদ", "production", "harvest", "yield"],
        "attributes": {"crop": "HAS_CROP", "production_amount": "HAS_PRODUCTION_AMOUNT"},
    },
}
json.dump(EVENT_SCHEMA, open(ARTIFACTS / "event_schema_config.json", "w"),
          ensure_ascii=False, indent=2)
print("event types:", list(EVENT_SCHEMA))

# %% [markdown]
# ## Load models (graceful if missing)
#
# If you haven't run notebooks 03/05 yet, the pipeline still works with rules
# only — model steps are skipped with a warning.

# %%
import torch

device = 0 if torch.cuda.is_available() else -1
ner_pipe, re_model, re_tokenizer = None, None, None

try:
    from transformers import pipeline
    # 'first' assigns each word its first sub-token's label, so a word whose
    # continuation sub-tokens got 'O' (e.g. সাভার**ে**) is not truncated to সা.
    ner_pipe = pipeline("token-classification", model=str(NER_DIR), tokenizer=str(NER_DIR),
                        aggregation_strategy="first", device=device)
    print("NER model loaded")
except Exception as exc:
    print(f"WARNING: NER model unavailable ({exc}) — dictionary fallback only")

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    re_tokenizer = AutoTokenizer.from_pretrained(str(RE_DIR))
    re_model = AutoModelForSequenceClassification.from_pretrained(str(RE_DIR)).eval()
    if device == 0:
        re_model.cuda()
    print("RE model loaded")
except Exception as exc:
    print(f"WARNING: RE model unavailable ({exc}) — rule-based RE only")

# %% [markdown]
# ## Stage 1 — sentence splitting (Bangla danda-aware)

# %%
SENT_SPLIT = re.compile(r"(?<=[।.!?])\s+")

def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(norm(text)) if s.strip()]

# %% [markdown]
# ## Stage 2 — NER (model + dictionary fallback)

# %%
WEAK_DICTS = {
    "VEHICLE": ["বাস", "ট্রাক", "মোটরসাইকেল", "প্রাইভেটকার", "অটোরিকশা", "car", "bus", "truck", "motorcycle"],
    "CROP": ["ধান", "আমন", "বোরো", "আউশ", "পাট", "গম", "আলু", "rice", "wheat", "jute", "potato"],
    "DISASTER_TYPE": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন", "flood", "cyclone", "fire", "earthquake"],
    "CRIME_TYPE": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "প্রতারণা", "মাদক", "murder", "theft", "robbery", "fraud", "drug"],
    "LOCATION": ["ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "সাভার",
                 "Dhaka", "Chattogram", "Sylhet", "Rajshahi", "Khulna", "Barishal", "Rangpur", "Savar"],
}

def ner_dictionary(sentence):
    ents = []
    for etype, entries in WEAK_DICTS.items():
        for entry in entries:
            for m in re.finditer(re.escape(entry) + r"[ঀ-৿]{0,3}", sentence, re.IGNORECASE):
                ents.append({"text": m.group(0), "type": etype,
                             "start": m.start(), "end": m.end(), "score": 0.5})
    return ents

def merge_adjacent(ents, sentence, max_gap=2):
    """Stitch adjacent same-type spans and re-slice the surface from the ORIGINAL
    sentence by char offset, so sub-word fragments rejoin: cyclo+ne → cyclone,
    Chat+ogram → Chattogram (the gap char is recovered from the source text)."""
    merged = []
    for e in sorted(ents, key=lambda x: x["start"]):
        if merged and e["type"] == merged[-1]["type"] and 0 <= e["start"] - merged[-1]["end"] <= max_gap:
            prev = merged[-1]
            prev["end"] = max(prev["end"], e["end"])
            prev["score"] = min(prev["score"], e["score"])
            prev["text"] = sentence[prev["start"]:prev["end"]].strip()
        else:
            e = {**e, "text": sentence[e["start"]:e["end"]].strip()}
            merged.append(e)
    return [e for e in merged if e["text"]]

def _ner_assemble(sentence, model_out):
    """Combine model spans + dictionary fill + adjacent-merge for one sentence."""
    ents = [{"text": e["word"].strip(), "type": e["entity_group"],
             "start": int(e["start"]), "end": int(e["end"]),
             "score": round(float(e["score"]), 4)} for e in model_out]
    taken = [(e["start"], e["end"]) for e in ents]
    for e in ner_dictionary(sentence):          # dict entities fill gaps (no overlaps)
        if not any(s < e["end"] and e["start"] < t for s, t in taken):
            ents.append(e)
    return merge_adjacent(ents, sentence)

def ner_predict(sentence):
    if sentence in NER_CACHE:                    # pre-filled by the GPU batch path
        return NER_CACHE[sentence]
    model_out = ner_pipe(sentence) if ner_pipe is not None else []
    ents = _ner_assemble(sentence, model_out)
    NER_CACHE[sentence] = ents
    return ents

# %% [markdown]
# ## Stage 3 — rule extractors (numbers, deaths, injuries …)
#
# Regexes handle Bangla numerals (০-৯) and count phrases in both languages.

# %%
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BN_WORD_NUM = {"এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6,
               "সাত": 7, "আট": 8, "নয়": 9, "দশ": 10}

def parse_number(tok):
    tok = norm(tok).translate(BN_DIGITS)
    if tok.isdigit():
        return int(tok)
    return BN_WORD_NUM.get(tok)

NUM = r"([০-৯\d]+|" + "|".join(BN_WORD_NUM) + r")"
RULES = {
    # NUM-first patterns go first — 'killed…NUM' style fallbacks can grab the
    # wrong number in "12 killed and 30 injured" sentences
    "deaths": [NUM + r"\s*(?:জন\s*)?(?:নিহত|মারা\s*গেছেন?|প্রাণ\s*হারিয়েছেন?)",
               NUM + r"\s*(?:people\s+)?(?:were\s+|was\s+|are\s+|is\s+)?(?:killed|dead|died)",
               r"(?:death\s+toll|killed|died)[^\d০-৯]{0,20}" + NUM],
    "injuries": [NUM + r"\s*(?:জন\s*)?আহত",
                 NUM + r"\s*(?:people\s+|others\s+)?(?:were\s+|was\s+)?injured",
                 r"(?:injured|hurt)[^\d০-৯]{0,20}" + NUM],
    "affected": [NUM + r"\s*(?:জন|পরিবার)?\s*ক্ষতিগ্রস্ত",
                 NUM + r"\s*(?:people\s+|families\s+)?(?:were\s+|was\s+)?affected"],
    "production_amount": [NUM + r"\s*(?:টন|মণ|হেক্টর)", NUM + r"\s*(?:tons?|tonnes?|hectares?|maunds?)"],
}

def apply_rules(sentence):
    out = {}
    for field, patterns in RULES.items():
        for pat in patterns:
            m = re.search(pat, sentence, re.IGNORECASE)
            if m:
                val = parse_number(m.group(1))
                if val is not None:
                    out[field] = val
                    break
    return out

assert apply_rules("সাভারে সংঘর্ষে ৩ জন নিহত ও পাঁচ জন আহত হয়েছেন।") == {"deaths": 3, "injuries": 5}
print("rule-extractor smoke test ok")

# %% [markdown]
# ## Stage 4 — event typing + candidate pairs + RE

# %%
# Prefer the trained event-type classifier (notebook 10) over keyword guessing.
# If event_type_scores.parquet exists, map article_id → predicted type; otherwise
# fall back to the trigger-word heuristic below.
ET_SCORES = ROOT / "data" / "generic" / "processed" / "event_type_scores.parquet"
CLASSIFIER_TYPE = {}
if ET_SCORES.exists():
    import pandas as pd
    _et = pd.read_parquet(ET_SCORES)
    _pcols = [c for c in _et.columns if c.startswith("p_")]
    for r in _et.itertuples(index=False):
        types = list(getattr(r, "predicted_types", []) or [])
        if types:  # highest-probability fired type wins as the primary event_type
            probs = {c[2:]: getattr(r, c) for c in _pcols}
            CLASSIFIER_TYPE[getattr(r, "article_id")] = max(types, key=lambda t: probs.get(t, 0))
    print(f"event-type classifier: loaded {len(CLASSIFIER_TYPE):,} typed articles from notebook 10")
else:
    print("no event_type_scores.parquet (run notebook 10) — using keyword typing fallback")

def detect_event_type(text, article_id=""):
    if article_id in CLASSIFIER_TYPE:               # trained classifier — trusted
        return CLASSIFIER_TYPE[article_id], 1
    scores = {et: sum(text.count(t) for t in cfg["triggers"]) for et, cfg in EVENT_SCHEMA.items()}
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] > 0 else (None, 0)

def find_trigger(sentence, event_type):
    for trig in EVENT_SCHEMA[event_type]["triggers"]:
        m = re.search(re.escape(trig) + r"[^\s।,.!?]*", sentence)
        if m:
            return m.group(0)
    return None

TYPE2REL = {  # rule-based RE: entity type co-occurring with a trigger → relation
    "LOCATION": "OCCURRED_IN", "DATE": "OCCURRED_ON", "VEHICLE": "INVOLVES_VEHICLE",
    "PERSON": "INVOLVES_PERSON", "ORG": "INVOLVES_ORG", "CROP": "HAS_CROP",
    "CRIME_TYPE": "HAS_CRIME_TYPE", "DISASTER_TYPE": "HAS_DISASTER_TYPE",
}

# Caches let the GPU path pre-compute NER/RE in big batches; the per-article
# assembly loop then reads them instead of calling the model one item at a time.
NER_CACHE = {}   # sentence -> [entities]
RE_CACHE = {}    # (sentence, head, tail) -> {relation, score} | None

def _re_mark(sentence, head, tail):
    hi, ti = sentence.find(head), sentence.find(tail)
    if hi < 0 or ti < 0:
        return None
    marked = sentence
    for start, length, tag in sorted([(hi, len(head), "E1"), (ti, len(tail), "E2")], reverse=True):
        marked = marked[:start] + f"[{tag}] " + marked[start:start + length] + f" [/{tag}]" + marked[start + length:]
    return marked

def re_model_predict(sentence, head, tail):
    if re_model is None:
        return None
    key = (sentence, head, tail)
    if key in RE_CACHE:                        # pre-filled by the GPU batch path
        return RE_CACHE[key]
    marked = _re_mark(sentence, head, tail)
    if marked is None:
        return None
    enc = re_tokenizer(marked, return_tensors="pt", truncation=True, max_length=256)
    if next(re_model.parameters()).is_cuda:
        enc = {k: v.cuda() for k, v in enc.items()}
    with torch.no_grad():
        probs = re_model(**enc).logits.softmax(-1)[0]
    i = int(probs.argmax())
    out = {"relation": re_model.config.id2label[i], "score": round(float(probs[i]), 4)}
    RE_CACHE[key] = out
    return out

def extract_relations(sentence, entities, event_type):
    """Rules first (high precision), RE model to confirm/override when confident."""
    trigger = find_trigger(sentence, event_type) if event_type else None
    relations = []
    if not trigger:
        return relations
    for ent in entities:
        rule_rel = TYPE2REL.get(ent["type"])
        model_out = re_model_predict(sentence, trigger, ent["text"])
        if model_out and model_out["relation"] != "NO_RELATION" and model_out["score"] >= 0.6:
            relations.append({"head": trigger, "relation": model_out["relation"],
                              "tail": ent["text"], "score": model_out["score"], "by": "model"})
        elif rule_rel:
            relations.append({"head": trigger, "relation": rule_rel,
                              "tail": ent["text"], "score": 0.55, "by": "rule"})
    return relations

# %% [markdown]
# ## Stage 5 — KG validation
#
# Entities that normalize into the gazetteer get a confidence boost; unknown
# "LOCATION"s are kept but down-weighted.

# %%
KG_TRIPLES = ROOT / "models" / "generic" / "kg" / "kg_triples.csv"
known_entities = set()
if KG_TRIPLES.exists():
    import pandas as pd
    kg = pd.read_csv(KG_TRIPLES)
    known_entities = set(kg.subject) | set(kg.object)
    print(f"KG loaded: {len(known_entities):,} known entities")
else:
    print("no KG yet (run notebook 06) — validation boost disabled")

def kg_validate(relations):
    for r in relations:
        if r["tail"] in known_entities:
            r["score"] = round(min(1.0, r["score"] + 0.15), 4)
            r["kg_validated"] = True
    return relations

# %% [markdown]
# ## Stage 6 — assemble the generic event JSON

# %%
def extract_event(article, article_id="", source="", published_at=""):
    """article text → generic event JSON (the full pipeline)."""
    text = norm(article)
    sentences = split_sentences(text)
    event_type, trigger_hits = detect_event_type(text, article_id)

    all_entities, all_relations, evidence, attributes = [], [], [], {}
    for sent in sentences:
        ents = ner_predict(sent)
        if not ents:
            continue
        rels = kg_validate(extract_relations(sent, ents, event_type))
        rules = apply_rules(sent)
        if ents or rels or rules:
            evidence.append(sent)
        all_entities += [{**e, "sentence": sent} for e in ents]
        all_relations += rels
        for k, v in rules.items():
            attributes.setdefault(k, v)

    # config-driven attributes from relations (rule values win — they're numeric-precise)
    if event_type:
        for attr, rel_name in EVENT_SCHEMA[event_type]["attributes"].items():
            vals = [r["tail"] for r in all_relations if r["relation"] == rel_name]
            if vals and attr not in attributes:
                attributes[attr] = vals[0] if len(vals) == 1 else vals

    def uniq(seq):
        return sorted({s for s in seq})

    lang = "bn" if re.search(r"[ঀ-৿]", text) else "en"
    n_signals = len(all_relations) + len(attributes)
    return {
        "event_id": f"evt_{abs(hash(text)) % 10**10}",
        "article_id": article_id,      # ← lets notebook 08 align pred↔silver by id
        "domain": "public_safety",
        "event_type": event_type or "unknown",
        "title": sentences[0][:120] if sentences else "",
        "summary": " ".join(evidence[:2])[:400],
        "language": lang,
        "source": source,
        "published_at": published_at,
        "locations": uniq(e["text"] for e in all_entities if e["type"] == "LOCATION"),
        "persons": uniq(e["text"] for e in all_entities if e["type"] == "PERSON"),
        "organizations": uniq(e["text"] for e in all_entities if e["type"] == "ORG"),
        "dates": uniq(e["text"] for e in all_entities if e["type"] == "DATE"),
        "numbers": uniq(e["text"] for e in all_entities if e["type"] in ("NUMBER", "QUANTITY")),
        "entities": [{k: e[k] for k in ("text", "type", "score")} for e in all_entities],
        "relations": all_relations,
        "attributes": attributes,
        "evidence_sentences": evidence[:5],
        "confidence": round(min(1.0, 0.3 + 0.1 * min(n_signals, 6) + 0.1 * min(trigger_hits, 1)), 2),
    }

# %% [markdown]
# ## Run on articles
#
# **Which articles to extract from** (`ARTICLE_SOURCE`):
#
# | value | set | rows | use |
# |---|---|---|---|
# | `'prefilter'` | Stage-A prefilter survivors (`02b_prefilter_results`) | ~46k | broad; every silver-labelled article is inside → best eval coverage |
# | `'pass1_filtered'` | Pass-1 event-positive (`04_pass1_filtered`) | ~7k | **same eval coverage, ~6× less compute** |
# | `'pass2_labeled'` | only article_ids that already have Pass-2 silver | ~7k | tightest 1:1 eval set |
# | `'cleaned_head'` | first `N_LIMIT_EXTRACT` cleaned rows | N | smoke test |
#
# Every prediction carries its `article_id`, so notebook 08 aligns pred↔silver
# exactly by id (no more fuzzy token-overlap matching).

# %%
import pandas as pd

ARTICLE_SOURCE  = "prefilter"     # ← 'prefilter' (46k) | 'pass1_filtered' | 'pass2_labeled' | 'cleaned_head'
N_LIMIT_EXTRACT = None            # cap articles (None = all). 46k full pass is GPU-heavy (~30-60+ min).

def _first(glob_pat):
    hits = sorted(Path(DATA_DIR).glob(glob_pat)) if Path(DATA_DIR).exists() else []
    return hits[0] if hits else None

def _labeled_ids():
    ids = set()
    for pat in ("*05_pass2*.parquet", "*06_pass2*.parquet", "*07_pass2*.parquet", "*07b_pass2*.parquet"):
        for p in sorted(Path(DATA_DIR).glob(pat)):
            if "dryrun" in p.stem.lower():
                continue
            try:
                ids |= set(pd.read_parquet(p, columns=["article_id"])["article_id"])
            except Exception:
                pass
    return ids

# body source (has article_id + title + body). Prefilter is the canonical 46k set.
body_src = _first("*02b_prefilter_results*.parquet") or _first("*02_cleaned*.parquet")
articles = []
if body_src is not None:
    bodies = pd.read_parquet(body_src)
    text_col = next((c for c in ("body", "text", "content", "article_text") if c in bodies.columns), None)
    if ARTICLE_SOURCE == "pass1_filtered":
        f = _first("*04_pass1_filtered*.parquet")
        keep = set(pd.read_parquet(f, columns=["article_id"])["article_id"]) if f else None
    elif ARTICLE_SOURCE == "pass2_labeled":
        keep = _labeled_ids()
    else:  # 'prefilter' or 'cleaned_head'
        keep = None
    if keep is not None:
        bodies = bodies[bodies["article_id"].isin(keep)]
    if ARTICLE_SOURCE == "cleaned_head":
        bodies = bodies.head(N_LIMIT_EXTRACT or 200)
    elif N_LIMIT_EXTRACT is not None:
        bodies = bodies.head(N_LIMIT_EXTRACT)
    for _, row in bodies.iterrows():
        title = str(row.get("title", "") or "")
        body = str(row[text_col]) if text_col else ""
        articles.append({"id": str(row["article_id"]),
                         "text": (f"{title}. {body}" if title else body).strip(),
                         "source": str(row.get("source", body_src.name)),
                         "published_at": str(row.get("published_at", ""))})
    print(f"loaded {len(articles):,} articles  (source={ARTICLE_SOURCE}, from {body_src.name})")

if not articles:
    # TODO: sync data/staging/ to Drive — falling back to built-in demo articles
    print("TODO: no staging parquets — using 3 built-in demo articles")
    articles = [
        {"id": "demo_bn_1", "text": "সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত ও পাঁচ জন আহত হয়েছেন। "
                                     "সোমবার সকালে ঢাকা-আরিচা মহাসড়কে এ দুর্ঘটনা ঘটে।", "source": "demo"},
        {"id": "demo_en_1", "text": "A cyclone hit Chattogram on Sunday. At least 12 people were killed "
                                     "and 4000 families affected. Rice fields were damaged.", "source": "demo"},
        {"id": "demo_bn_2", "text": "রাজশাহীতে এ বছর বোরো ধানের উৎপাদন ২০ টন বেড়েছে বলে জানিয়েছে কৃষি বিভাগ।",
         "source": "demo"},
    ]

# %% [markdown]
# ## GPU-conditional batching
#
# If a GPU is present, pre-compute NER + RE for the whole batch into caches with
# a few large batched forwards; the per-article loop then just reads them. On
# CPU this is skipped and each article computes model calls on demand (slower but
# no batching overhead). Either way the extracted output is identical.

# %%
from tqdm.auto import tqdm

# on GPU we batch NER+RE into caches up front; on CPU we compute per call
USE_GPU_BATCH = torch.cuda.is_available() and (ner_pipe is not None or re_model is not None)
NER_BATCH, RE_BATCH = 128, 256

def prefill_caches(articles):
    # 1. all unique sentences across the batch → one NER forward
    art_sents = [(a, split_sentences(norm(a["text"]))) for a in articles]
    uniq_sents = list({s for _, sents in art_sents for s in sents})
    if ner_pipe is not None and uniq_sents:
        outs = ner_pipe(uniq_sents, batch_size=NER_BATCH)   # HF batches on GPU
        for sent, out in tqdm(zip(uniq_sents, outs), total=len(uniq_sents), desc="NER batch"):
            NER_CACHE[sent] = _ner_assemble(sent, out)
    else:
        for sent in uniq_sents:
            NER_CACHE.setdefault(sent, _ner_assemble(sent, []))

    # 2. every candidate (sentence, trigger, entity) pair → one RE forward
    if re_model is None:
        return
    pairs = []
    for a, sents in art_sents:
        etype, _ = detect_event_type(norm(a["text"]), a.get("id", ""))
        if not etype:
            continue
        for sent in sents:
            trig = find_trigger(sent, etype)
            if not trig:
                continue
            for ent in NER_CACHE.get(sent, []):
                key = (sent, trig, ent["text"])
                if key not in RE_CACHE:
                    marked = _re_mark(sent, trig, ent["text"])
                    if marked is None:
                        RE_CACHE[key] = None
                    else:
                        pairs.append((key, marked))
    seen, uniq_pairs = set(), []
    for key, marked in pairs:            # dedup identical marked strings
        if key not in seen:
            seen.add(key); uniq_pairs.append((key, marked))
    cuda = next(re_model.parameters()).is_cuda
    for s in tqdm(range(0, len(uniq_pairs), RE_BATCH), desc="RE batch"):
        chunk = uniq_pairs[s:s + RE_BATCH]
        enc = re_tokenizer([m for _, m in chunk], return_tensors="pt",
                           truncation=True, max_length=256, padding=True)
        if cuda:
            enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            probs = re_model(**enc).logits.softmax(-1).cpu().numpy()
        for (key, _), row in zip(chunk, probs):
            i = int(row.argmax())
            RE_CACHE[key] = {"relation": re_model.config.id2label[i], "score": round(float(row[i]), 4)}

# %% [markdown]
# ## Run

# %%
if USE_GPU_BATCH:
    print(f"GPU detected — batch prefilling NER/RE for {len(articles):,} articles "
          f"(NER_BATCH={NER_BATCH}, RE_BATCH={RE_BATCH})")
    prefill_caches(articles)
else:
    print("no GPU (or models absent) — per-article CPU path")

results = [extract_event(a["text"], a["id"], a.get("source", ""), a.get("published_at", ""))
           for a in tqdm(articles, desc="extract")]

out_path = ARTIFACTS / "sample_extracted_events.jsonl"
with open(out_path, "w") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(results):,} events → {out_path}")

# %% [markdown]
# ## Inspection

# %%
print(json.dumps(results[0], ensure_ascii=False, indent=2)[:2000])
from collections import Counter
print("\nevent types:", dict(Counter(r["event_type"] for r in results)))
