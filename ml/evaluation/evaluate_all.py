# %% [markdown]
# # 08 — Evaluation & Error Analysis
#
# **Purpose:** score the end-to-end pipeline (notebook 07 output) against your
# existing **LLM JSON as silver reference**. Silver ≠ gold — treat numbers as
# relative progress signals between iterations, not absolute truth.
#
# Metrics: event-type accuracy, entity P/R/F1 (exact + partial), relation
# P/R/F1, JSON field-level exact match. Error CSVs land in `reports/`.

# %%
import json, os, re, unicodedata
from collections import Counter, defaultdict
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
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVENTS = ROOT / "data" / "events"          # optional extra LLM JSON drop-zone
ARTIFACTS = ROOT / "artifacts" / "generic"
REPORTS = ROOT / "reports" / "generic"
REPORTS.mkdir(parents=True, exist_ok=True)

from ml.common.runlog import backup_files, write_jsonl
from ml.common.splits import ArticleSplits

backup_files(REPORTS, ("e2e_*", "ner_errors.csv", "re_errors.csv", "json_field_errors.csv"))

def norm(s):
    return unicodedata.normalize("NFC", str(s)).strip().lower()

# %% [markdown]
# ## Load predictions + silver references, align by text overlap
#
# If your event JSON has stable article ids matching notebook 07's inputs,
# alignment is exact; otherwise we align on evidence-sentence overlap.

# %%
pred_path = ARTIFACTS / "sample_extracted_events.jsonl"
assert pred_path.exists(), "run notebook 07 first"
preds = [json.loads(l) for l in pred_path.read_text().splitlines()]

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

silver = []
if Path(DATA_DIR).exists():  # primary: staging pass-2 parquets
    for p in sorted(Path(DATA_DIR).glob("*.parquet")):
        name = p.stem.lower()
        if "dryrun" in name or not (name.startswith(("s05", "s06", "s07")) or "pass2" in name):
            continue
        try:
            df = pd.read_parquet(p)
        except Exception as exc:
            print(f"skip {p.name}: {exc}")
            continue
        silver += [_flatten({k: _sanitize(v) for k, v in row.items()}) for _, row in df.iterrows()]
for p in sorted(EVENTS.glob("**/*")):  # secondary: loose JSON
    if p.suffix == ".json":
        try:
            obj = json.loads(p.read_text())
            silver += obj if isinstance(obj, list) else [obj]
        except Exception:
            pass
    elif p.suffix == ".jsonl":
        for line in p.read_text().splitlines():
            try:
                silver.append(json.loads(line))
            except Exception:
                pass
print(f"{len(preds)} predictions, {len(silver)} silver events")

def evidence_text(ev):
    """Joined evidence from any known schema (staging evidence_spans included)."""
    out = []
    spans = ev.get("evidence_spans")
    if isinstance(spans, list):
        out += [s.get("text", "") for s in spans if isinstance(s, dict)]
    for key in ("evidence_sentences", "summary"):
        v = ev.get(key)
        if isinstance(v, list):
            out += [s for s in v if isinstance(s, str)]
        elif isinstance(v, str):
            out.append(v)
    return " ".join(out)

def token_overlap(a, b):
    ta, tb = set(norm(a).split()), set(norm(b).split())
    return len(ta & tb) / max(1, len(ta | tb))

# Score held-out articles only. The table must be the one the models were
# trained with, so it is loaded, never built here.
article_splits = ArticleSplits.load(ROOT)
n_all = len(preds)
preds = [p for p in preds
         if p.get("article_id") and article_splits.split_of(p["article_id"]) == "test"]
silver = [s for s in silver
          if not s.get("article_id") or article_splits.split_of(s["article_id"]) == "test"]
print(f"held-out test articles only: {len(preds):,} of {n_all:,} predictions kept")
assert preds, "no predictions for test articles — run notebook 07 over the test split"

# Primary alignment: by article_id (notebook 07 now stamps it on every prediction).
# One article can hold several silver events (event_index 0,1,…), so merge them
# into a single reference: majority event_type, and every known field unioned.

silver_by_id = defaultdict(list)
for ev in silver:
    aid = ev.get("article_id")
    if aid:
        silver_by_id[aid].append(ev)

def merge_silver(evs):
    merged = {"article_id": evs[0].get("article_id"),
              "event_type": Counter(str(e.get("event_type", "")) for e in evs).most_common(1)[0][0],
              "evidence_spans": []}
    for e in evs:
        for k, v in e.items():
            if k in ("article_id", "event_type"):
                continue
            merged.setdefault(k, [])
            if isinstance(merged[k], list):
                merged[k].extend(v if isinstance(v, list) else [v])
    return merged

pairs = []
for pred in preds:
    aid = pred.get("article_id")
    if aid and aid in silver_by_id:
        pairs.append((pred, merge_silver(silver_by_id[aid]), 1.0))

# No id matches → diagnose instead of grinding through an O(preds × silver)
# fuzzy fallback (7k × 9k ≈ 70M comparisons = effectively a hang).
if not pairs:
    n_with_id = sum(1 for p in preds if p.get("article_id"))
    if n_with_id == 0:
        raise SystemExit(
            "Predictions carry NO 'article_id' → they were produced by an OLD notebook 07. "
            "Re-run the UPDATED notebook 07 (it stamps article_id on every event), which "
            "regenerates artifacts/generic/sample_extracted_events.jsonl, then re-run this cell.")
    if len(preds) * len(silver) > 1_000_000:
        raise SystemExit(
            f"{n_with_id:,} predictions have article_id but NONE match the {len(silver_by_id):,} "
            "silver article_ids — the id spaces differ. Check that notebook 07 ran on the same "
            "corpus as the Pass-2 parquets. (Skipping the O(N×M) fuzzy fallback so this doesn't hang.)")
    # small enough to fuzzy-match safely; pre-tokenize silver once
    print("no id matches — small fuzzy-overlap fallback")
    silver_tok = [set(norm(evidence_text(ref)).split()) for ref in silver]
    used = set()
    for pred in preds:
        pt = set(norm(evidence_text(pred)).split())
        best, best_score = None, 0.15
        for i, st in enumerate(silver_tok):
            if i in used:
                continue
            s = len(pt & st) / max(1, len(pt | st))
            if s > best_score:
                best, best_score = i, s
        if best is not None:
            used.add(best)
            pairs.append((pred, silver[best], best_score))

write_jsonl(REPORTS / "e2e_aligned_pairs.jsonl",
            [{"article_id": p.get("article_id"), "alignment_score": score,
              "prediction": p, "reference": ref} for p, ref, score in pairs])
n_events = sum(1 for p in preds if p.get("event_type", "unknown") != "unknown")
print(f"predictions: {len(preds):,}  ({n_events:,} typed as events)  |  aligned pairs: {len(pairs):,}")
assert pairs, ("no prediction↔silver alignment — run notebook 07 with ARTICLE_SOURCE in "
               "{'prefilter','pass1_filtered','pass2_labeled'} so predictions cover silver-labelled articles")

# %% [markdown]
# ## Metric helpers — exact and partial set matching

# %%
def set_prf(pred_set, gold_set, partial=False):
    pred_set, gold_set = {norm(x) for x in pred_set if str(x).strip()}, \
                         {norm(x) for x in gold_set if str(x).strip()}
    if partial:
        tp_p = sum(1 for p in pred_set if any(p in g or g in p for g in gold_set))
        tp_g = sum(1 for g in gold_set if any(p in g or g in p for p in pred_set))
    else:
        tp_p = tp_g = len(pred_set & gold_set)
    prec = tp_p / len(pred_set) if pred_set else (1.0 if not gold_set else 0.0)
    rec = tp_g / len(gold_set) if gold_set else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1

_BAD = {"", "none", "nan", "null"}   # merge_silver wraps fields in lists, so None
                                     # would otherwise leak in as the string "None"

def silver_values(ref, keys):
    out = []
    for k in keys:
        v = ref.get(k)
        for x in (v if isinstance(v, list) else [v]):
            if x is None:
                continue
            s = str(x).strip()
            if s and s.lower() not in _BAD:
                out.append(s)
    return out

# %% [markdown]
# ## 1 — Event-type accuracy

# %%
type_rows = []
for pred, ref, _ in pairs:
    gold_t, pred_t = norm(ref.get("event_type", "")), norm(pred.get("event_type", ""))
    type_rows.append({"gold": gold_t, "pred": pred_t, "correct": gold_t == pred_t})
type_df = pd.DataFrame(type_rows)
event_type_acc = type_df.correct.mean()
print(f"event-type accuracy: {event_type_acc:.3f}")
print(pd.crosstab(type_df.gold, type_df.pred))

# %% [markdown]
# ## 2 — Entity precision/recall/F1 (exact + partial)

# %%
# Only `locations` is comparable: Pass-2 silver stores location_text (a string),
# but tracks people/orgs as *counts* (victim_count, suspect_count), not name
# lists — so NER person/org spans have nothing to match against. Evaluating them
# here just produced artifacts (persons recall 1.0 = empty gold). Persons/orgs
# quality is measured intrinsically in notebook 03 (seqeval), not end-to-end.
ENTITY_FIELDS = {
    "locations": ["location", "locations", "district", "place", "location_text"],
}
ent_scores, ner_errors = defaultdict(list), []
for pred, ref, _ in pairs:
    for field, silver_keys in ENTITY_FIELDS.items():
        gold = silver_values(ref, silver_keys)
        got = pred.get(field, [])
        for mode in ("exact", "partial"):
            p, r, f = set_prf(got, gold, partial=(mode == "partial"))
            ent_scores[(field, mode)].append((p, r, f))
        for g in gold:
            if not any(norm(g) in norm(x) or norm(x) in norm(g) for x in got):
                ner_errors.append({"field": field, "kind": "miss", "gold": g,
                                   "pred": "; ".join(got), "event_id": pred["event_id"]})
        for x in got:
            if gold and not any(norm(g) in norm(x) or norm(x) in norm(g) for g in gold):
                ner_errors.append({"field": field, "kind": "spurious", "gold": "; ".join(gold),
                                   "pred": x, "event_id": pred["event_id"]})

ent_rows = [{"field": f, "mode": m,
             "precision": sum(s[0] for s in v) / len(v),
             "recall": sum(s[1] for s in v) / len(v),
             "f1": sum(s[2] for s in v) / len(v)}
            for (f, m), v in ent_scores.items()]
ent_df = pd.DataFrame(ent_rows).round(3)
pd.DataFrame(ner_errors).to_csv(REPORTS / "ner_errors.csv", index=False)
print(ent_df.to_string(index=False))

# %% [markdown]
# ## 3 — Relation precision/recall/F1
#
# Silver relations are reconstructed from the reference JSON's fields with the
# notebook-04 mapping, then compared as (relation, tail) pairs.

# %%
FIELD2REL = {  # covers staging Pass-2 field names plus generic JSON names
    "location": "OCCURRED_IN", "locations": "OCCURRED_IN", "district": "OCCURRED_IN",
    "location_text": "OCCURRED_IN",
    "date": "OCCURRED_ON", "event_date_text": "OCCURRED_ON",
    "vehicles": "INVOLVES_VEHICLE", "vehicle": "INVOLVES_VEHICLE",
    "vehicles_involved": "INVOLVES_VEHICLE",
    "deaths": "HAS_DEATH_COUNT", "death_count": "HAS_DEATH_COUNT",
    "injuries": "HAS_INJURY_COUNT", "injured_count": "HAS_INJURY_COUNT",
    "injury_count": "HAS_INJURY_COUNT",
    "affected_count": "HAS_AFFECTED_COUNT", "displaced_count": "HAS_AFFECTED_COUNT",
    "crop": "HAS_CROP", "crops": "HAS_CROP", "crop_name": "HAS_CROP",
    "production_amount": "HAS_PRODUCTION_AMOUNT", "yield_value": "HAS_PRODUCTION_AMOUNT",
    "crime_type": "HAS_CRIME_TYPE", "crime_subtype": "HAS_CRIME_TYPE",
    "disaster_type": "HAS_DISASTER_TYPE", "disaster_subtype": "HAS_DISASTER_TYPE",
    "persons": "INVOLVES_PERSON", "organizations": "INVOLVES_ORG",
}
rel_scores, re_errors = [], []
for pred, ref, _ in pairs:
    gold_rels = set()
    for field, rel in FIELD2REL.items():
        for v in silver_values(ref, [field]):
            gold_rels.add((rel, norm(v)))
    pred_rels = {(r["relation"], norm(r["tail"])) for r in pred.get("relations", [])}
    # partial tail match: suffix-tolerant containment
    def rel_match(a, b):
        return a[0] == b[0] and (a[1] in b[1] or b[1] in a[1])
    tp_p = sum(1 for p_ in pred_rels if any(rel_match(p_, g) for g in gold_rels))
    tp_g = sum(1 for g in gold_rels if any(rel_match(p_, g) for p_ in pred_rels))
    prec = tp_p / len(pred_rels) if pred_rels else (1.0 if not gold_rels else 0.0)
    rec = tp_g / len(gold_rels) if gold_rels else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    rel_scores.append((prec, rec, f1))
    for g in gold_rels:
        if not any(rel_match(p_, g) for p_ in pred_rels):
            re_errors.append({"kind": "miss", "relation": g[0], "tail": g[1],
                              "event_id": pred["event_id"]})
    for p_ in pred_rels:
        if not any(rel_match(p_, g) for g in gold_rels):
            re_errors.append({"kind": "spurious", "relation": p_[0], "tail": p_[1],
                              "event_id": pred["event_id"]})

n = len(rel_scores)
rel_p, rel_r, rel_f = (sum(s[i] for s in rel_scores) / n for i in range(3))
pd.DataFrame(re_errors).to_csv(REPORTS / "re_errors.csv", index=False)
print(f"relations: precision {rel_p:.3f}, recall {rel_r:.3f}, F1 {rel_f:.3f}")

# %% [markdown]
# ## 4 — JSON field-level exact match

# %%
FIELD_KEYS = {  # pred attribute → silver keys (staging Pass-2 names included)
    "deaths": ["deaths", "death_count"],
    "injuries": ["injuries", "injured_count", "injury_count"],
    "affected": ["affected_count", "displaced_count"],
    "crop": ["crop", "crop_name"],
    "production_amount": ["production_amount", "yield_value"],
    "crime_type": ["crime_type", "crime_subtype"],
    "disaster_type": ["disaster_type", "disaster_subtype"],
}
field_rows, field_errors = [], []
for pred, ref, _ in pairs:
    attrs = pred.get("attributes", {})
    for field, silver_keys in FIELD_KEYS.items():
        gold = silver_values(ref, silver_keys)
        if not gold:
            continue
        got = attrs.get(field)
        got_l = [norm(x) for x in (got if isinstance(got, list) else [got])] if got is not None else []
        hit = any(norm(g) in got_l for g in gold)
        field_rows.append({"field": field, "match": hit})
        if not hit:
            field_errors.append({"field": field, "gold": "; ".join(map(str, gold)),
                                 "pred": str(got), "event_id": pred["event_id"],
                                 "event_type": pred.get("event_type")})
field_df = pd.DataFrame(field_rows)
if len(field_df):
    print(field_df.groupby("field").match.agg(["mean", "count"]).round(3))
pd.DataFrame(field_errors).to_csv(REPORTS / "json_field_errors.csv", index=False)

# %% [markdown]
# ## Top confusion cases
#
# The classic failure modes to inspect first:

# %%
def show(title, rows):
    print(f"\n### {title} ({len(rows)})")
    for r in rows[:5]:
        print("  ", r)

errors_df = pd.DataFrame(ner_errors) if ner_errors else pd.DataFrame(columns=["field", "kind"])
show("location errors", [r for r in ner_errors if r["field"] == "locations"])
show("ORG vs FACILITY confusion",
     [r for r in ner_errors if r["field"] == "organizations"])
show("death vs injury count confusion",
     [r for r in field_errors if r["field"] in ("deaths", "injuries")])
show("disaster vs accident (fire) confusion",
     [r for r in type_rows if not r["correct"] and "fire" in (r["gold"] + r["pred"])]
     or [r for r in type_rows if not r["correct"]])
show("crop amount extraction errors",
     [r for r in field_errors if r["field"] == "production_amount"])

# %% [markdown]
# ## Summary + recommendations

# %%
summary = {
    "split": "test",
    "article_table_sha256": article_splits.manifest["table_sha256"],
    "aligned_pairs": len(pairs),
    "event_type_accuracy": round(float(event_type_acc), 3),
    "entity_f1": {f"{f}_{m}": round(next(r["f1"] for r in ent_rows if r["field"] == f and r["mode"] == m), 3)
                  for f in ENTITY_FIELDS for m in ("exact", "partial")} if ent_rows else {},
    "relation_f1": round(rel_f, 3),
    "field_exact_match": round(float(field_df.match.mean()), 3) if len(field_df) else None,
}
json.dump(summary, open(REPORTS / "e2e_eval_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))

print("""
Recommendations for the next iteration (check which apply from the CSVs):
1. Low location recall → grow the gazetteer (GeoNames BD dump) and add
   upazila-level names; suffix stripping may need longer suffix list.
2. death/injury swaps → tighten the rule regexes (they fire before the RE
   model); add negative lookahead so 'আহত' never matches the deaths pattern.
3. fire → accident/disaster confusion → make fire events disaster only when
   no vehicle entity co-occurs (config change in EVENT_SCHEMA, not code).
4. Spurious relations at score ≈0.55 → those are rule-based; raise the RE
   model threshold or train it longer (epochs 2 → 5) to let the model decide.
5. Add more silver data: every new LLM-labeled article improves notebooks
   02/04 for free — re-run 02→05 after each batch.
""")
