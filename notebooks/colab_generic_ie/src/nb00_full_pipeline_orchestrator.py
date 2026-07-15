# %% [markdown]
# # 00 — Full Pipeline Orchestrator (mission control, one notebook)
#
# The **whole funnel in a single notebook**, LLM-free at serve time:
#
# ```
# raw corpus  (~765k)                     Stage 0  ingest / discover
#   → clean + dedup                       Stage 1
#   → prefilter (keyword+embedding UNION) Stage 2   → ~46k
#   → relevance gate       (nb13 model)   Stage 3
#   → event-type router    (nb10 model)   Stage 4
#   → evidence selection   (nb12 model)   Stage 5
#   → NER → RE → KG → JSON (nb03/05/06/07)Stage 6   → structured events
# ```
#
# This notebook **orchestrates** — it loads the models the training notebooks
# (03/05/06/10/12/13) already produced and runs them end-to-end. It does **not**
# train. Each stage:
#
# * **explores** its data (counts, distributions, language mix, samples),
# * is **monitored** (wall-time, throughput, peak GPU memory, in→out rows),
# * is **resumable** (skips if its cached parquet exists; `FORCE` to recompute),
# * feeds a live **funnel ledger** rendered at the end (`765k → … → events`).
#
# Run top-to-bottom on a GPU runtime. Set `NEWSINTEL_ROOT` if the repo lives
# elsewhere. Every stage can be toggled off in `CFG["run"]` for partial passes.

# %% [markdown]
# ## Setup — Drive, paths, repo import, HF auth

# %%
import json, os, sys, time, unicodedata
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")

if REPO_DIR.startswith("/content/drive") and not Path(DRIVE_ROOT).exists():
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"Drive mount unavailable ({exc}); set NEWSINTEL_ROOT to a local path")

ROOT = Path(REPO_DIR)
DATA_DIR = ROOT / "data" / "staging"                 # raw / clean / prefilter parquets
LLM_DIR = ROOT / "data" / "llm_calls"
PROCESSED = ROOT / "data" / "generic" / "processed"  # relevance/event-type/evidence scores
ARTIFACTS = ROOT / "artifacts" / "generic"
REPORTS = ROOT / "reports" / "generic"
MODELS = ROOT / "models" / "generic"
for d in (PROCESSED, ARTIFACTS, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

# Import the staging pipeline (ingest/clean/prefilter) straight from the repo so
# Stage 0-2 reuse the *exact* production code, not a re-implementation.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

print("REPO_DIR :", REPO_DIR)
print("staging  :", DATA_DIR, "(exists)" if DATA_DIR.exists() else "(MISSING)")
print("models   :", MODELS, "(exists)" if MODELS.exists() else "(MISSING — run 03/05/06/10/12/13)")


# %% [markdown]
# ## Hugging Face auth (Colab secret → `.env` fallback)
#
# Same resolver as the training notebooks: env → Colab secret → a `.env` file
# (`backend/.env` first; override with `HF_ENV_FILE`). Works in a VS Code remote
# session where Colab secrets aren't available.

# %%
def _resolve_hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"], "env"
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok, "colab-secret"
    except Exception:
        pass
    for c in (os.environ.get("HF_ENV_FILE"), f"{REPO_DIR}/backend/.env",
              f"{REPO_DIR}/.env", f"{REPO_DIR}/data/llm_calls/.env"):
        if c and Path(c).exists():
            for line in Path(c).read_text().splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN") and "=" in line:
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if tok:
                        return tok, c
    return None, None

_tok, _src = _resolve_hf_token()
if _tok:
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = _tok
    try:
        from huggingface_hub import login
        login(token=_tok, add_to_git_credential=False)
    except Exception as exc:
        print(f"hf login skipped ({exc}); token still set in env")
    print(f"HF_TOKEN loaded from {_src}")
else:
    print("no HF_TOKEN found — public models still download (may be rate-limited)")

# %% [markdown]
# ## Config — what to run, limits, thresholds
#
# * `run.*` — toggle any stage off to reuse its cached parquet only.
# * `force.*` — recompute a stage even if its cache exists.
# * `n_limit_raw` — cap the raw corpus for a fast smoke test (`None` = full 765k).
# * `n_limit_extract` — cap Stage-5/6 (the GPU-heavy per-sentence stages).

# %%
CFG = {
    # candidate globs for the raw canonical corpus (first non-empty wins); the
    # widest fallback picks the largest *.parquet under data/staging.
    "raw_glob": ["*01_ingest*canonical*.parquet", "*01_ingest*.parquet",
                 "*canonical*.parquet", "*s01*.parquet"],
    "run": {"clean": True, "prefilter": True, "relevance": True,
            "event_type": True, "evidence": True, "extract": True},
    "force": {"clean": False, "prefilter": False, "relevance": False,
              "event_type": False, "evidence": False, "extract": False},
    "n_limit_raw": None,          # cap raw rows (None = all). e.g. 5000 for a smoke run
    "n_limit_extract": None,      # cap Stage 5/6 articles (None = all relevant)
    "prefilter": {"cosine_threshold": 0.60, "cosine_threshold_bn": 0.72,
                  "blob_char_limit": 800},
    "evidence_top_k": 3,          # sentences kept per (article, target)
    "evidence_batch": 64,
    # Stage 3/4 abort if a cached score file doesn't cover the articles entering
    # the stage (unscored rows would be dropped silently). True = proceed on the
    # scored subset anyway, knowing the funnel counts describe that subset only.
    "allow_coverage_gap": False,
    "seed": 0,
}
print(json.dumps(CFG, indent=2))

# %% [markdown]
# ## Monitoring harness — funnel ledger + stage timer + EDA panel
#
# `Stage(name, n_in)` is a context manager that times the stage, records peak GPU
# memory, computes throughput, and appends one row to the global `FUNNEL` ledger
# (rendered as a funnel table + bar chart at the end). `explore(df, name)` is the
# per-step data-exploration panel: shape, key distributions, a few samples.

# %%
import numpy as np
import pandas as pd
import torch

try:
    from IPython.display import display
except Exception:                       # plain-python fallback
    def display(x): print(x)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
print(f"device: {DEVICE}  ({GPU_NAME})")

FUNNEL = []   # one row per stage: {stage, n_in, n_out, secs, rows_per_s, gpu_gb, note}

class Stage:
    """Time + monitor one pipeline stage; call .set_out(n) before exiting."""
    def __init__(self, name, n_in=None):
        self.name, self.n_in, self.n_out, self.note = name, n_in, None, ""
    def set_out(self, n_out, note=""):
        self.n_out, self.note = int(n_out), note
        return self
    def __enter__(self):
        self.t0 = time.time()
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(f"\n{'=' * 72}\n▶  {self.name}   (in={self.n_in if self.n_in is not None else '—'})")
        return self
    def __exit__(self, *exc):
        secs = time.time() - self.t0
        gpu = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0.0
        n_out = self.n_out if self.n_out is not None else (self.n_in or 0)
        rps = n_out / secs if secs > 0 else 0.0
        FUNNEL.append({"stage": self.name, "n_in": self.n_in, "n_out": n_out,
                       "secs": round(secs, 1), "rows_per_s": round(rps, 1),
                       "gpu_gb": round(gpu, 2), "note": self.note})
        drop = (f"  ({100 * (1 - n_out / self.n_in):.1f}% cut)"
                if self.n_in and n_out is not None and self.n_in > 0 else "")
        print(f"✓  {self.name}: {self.n_in}{n_out}{drop}  |  "
              f"{secs:.1f}s  {rps:.0f}/s  peak-gpu {gpu:.2f}GB  {self.note}")
        return False   # never swallow exceptions

def explore(df, name, dist_cols=("source", "language", "event_type"), n=3):
    """Per-step EDA panel: shape, key distributions, a few sample rows."""
    print(f"\n── EDA · {name} ──  rows={len(df):,}  cols={len(df.columns)}")
    print("columns:", list(df.columns))
    for c in dist_cols:
        if c in df.columns:
            vc = df[c].astype(str).value_counts().head(8)
            print(f"  {c}: " + ", ".join(f"{k}={v:,}" for k, v in vc.items()))
    if len(df):
        show = [c for c in ("article_id", "title", "source", "language",
                            "word_count", "p_relevant", "predicted_types") if c in df.columns]
        display(df[show].head(n) if show else df.head(n))

# Never auto-pick these: they are per-row decision/audit logs, not article sets
# (e.g. 02b_prefilter_decisions.parquet has article_id+kept but no title/body —
# picking it silently yields empty text for every article).
_EXCLUDE_STEMS = ("dryrun", "decisions", "report", "metrics")

def _first(globs, base=DATA_DIR):
    """First existing parquet matching any glob, skipping decision/audit logs."""
    if isinstance(globs, str):
        globs = [globs]
    for g in globs:
        hits = sorted(base.glob(g)) if base.exists() else []
        hits = [h for h in hits if not any(x in h.stem.lower() for x in _EXCLUDE_STEMS)]
        if hits:
            return hits[0]
    return None

def _require_text(df, name):
    """Fail fast if a frame that must carry article text doesn't. Producing
    38k events from empty strings is worse than crashing."""
    col = next((c for c in ("body", "text", "content", "article_text") if c in df.columns), None)
    assert col is not None, (
        f"{name} has no body/text column — got {list(df.columns)}.\n"
        f"You are probably pointing at a decisions/audit parquet instead of an "
        f"article set (needs article_id + title + body).")
    nonempty = df[col].fillna("").astype(str).str.strip().ne("").mean()
    assert nonempty > 0.5, (
        f"{name}: only {nonempty:.1%} of '{col}' is non-empty — refusing to extract from blanks.")
    return col

print("monitoring harness ready")

# %% [markdown]
# ## Stage 0 — raw corpus (ingest / discover)
#
# Loads the canonical raw parquet produced by staging `01_ingest`. If none of the
# configured globs match, it falls back to the **largest** parquet under
# `data/staging/` and reports what it picked. This is the top of the funnel
# (~765k on the full Drive corpus).

# %%
raw_path = _first(CFG["raw_glob"])
if raw_path is None and DATA_DIR.exists():
    cands = [(p, p.stat().st_size) for p in DATA_DIR.glob("*.parquet")
             if "dryrun" not in p.stem.lower()]
    raw_path = max(cands, key=lambda x: x[1])[0] if cands else None

with Stage("Stage 0 · raw ingest") as st:
    assert raw_path is not None, (
        f"no raw parquet found under {DATA_DIR}. Set CFG['raw_glob'] or NEWSINTEL_ROOT.")
    raw = pd.read_parquet(raw_path)
    if CFG["n_limit_raw"]:
        raw = raw.head(CFG["n_limit_raw"])
    # normalise the column the downstream stages expect
    if "language" not in raw.columns:
        raw["language"] = np.where(raw.get("body", "").astype(str).str.contains(r"[ঀ-৿]"), "bn", "en")
    st.set_out(len(raw), note=f"from {raw_path.name}")

explore(raw, "raw corpus")

# %% [markdown]
# ## Stage 1 — clean + dedup
#
# Reuses `newsintel_staging.pipeline.clean.clean_articles` (whitespace normalise,
# recompute `body_hash`/`word_count`, drop empty/short/duplicate). Skips to the
# cached `*02_cleaned*` parquet when present unless `force.clean`.

# %%
clean_cache = _first("*02_clean*.parquet")

with Stage("Stage 1 · clean+dedup", n_in=len(raw)) as st:
    if CFG["run"]["clean"] and (CFG["force"]["clean"] or clean_cache is None):
        from newsintel_staging.pipeline.clean import clean_articles
        cleaned, dedup_report = clean_articles(raw)
        note = f"dropped {len(raw) - len(cleaned):,}"
    elif clean_cache is not None:
        cleaned = pd.read_parquet(clean_cache)
        note = f"cached {clean_cache.name}"
    else:
        cleaned = raw.copy()
        note = "clean OFF — passthrough"
    st.set_out(len(cleaned), note=note)

explore(cleaned, "cleaned articles")

# %% [markdown]
# ## Stage 2 — prefilter (keyword + embedding + heuristic UNION) → ~46k
#
# Reuses `newsintel_staging.pipeline.prefilter.prefilter_articles` — the same
# recall-tuned 3-signal union that produces the 46k set. First run encodes every
# article with multilingual-MiniLM (GPU-accelerated, cached to
# `data/staging/`), so re-runs are near-instant. Cached `*02b_prefilter*` is
# reused unless `force.prefilter`.

# %%
# The survivor set WITH bodies. _first() already skips *_decisions.parquet, which
# is a decision log (article_id + kept, no body) and not usable as an article set.
pref_cache = _first(["*02b_prefilter_results*.parquet", "*02b_prefilter*.parquet"])
# Fallback: only the decisions log is on Drive → rebuild survivors by joining its
# kept ids back onto `cleaned`, which carries title/body.
pref_decisions = _first(["*02b_prefilter_decisions*.parquet"],
                        base=DATA_DIR) if pref_cache is None else None
if pref_decisions is None and pref_cache is None and DATA_DIR.exists():
    _d = sorted(DATA_DIR.glob("*02b_prefilter_decisions*.parquet"))
    pref_decisions = _d[0] if _d else None

with Stage("Stage 2 · prefilter", n_in=len(cleaned)) as st:
    if CFG["run"]["prefilter"] and (CFG["force"]["prefilter"] or pref_cache is None):
        # sentence-transformers is the only extra dep the prefilter needs
        try:
            import sentence_transformers  # noqa: F401
        except Exception:
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                            "sentence-transformers"], check=False)
        from newsintel_staging.pipeline.prefilter import prefilter_articles
        prefiltered, decisions, report = prefilter_articles(
            cleaned,
            cosine_threshold=CFG["prefilter"]["cosine_threshold"],
            cosine_threshold_bn=CFG["prefilter"]["cosine_threshold_bn"],
            blob_char_limit=CFG["prefilter"]["blob_char_limit"],
            embedding_cache_dir=DATA_DIR,
        )
        note = "computed"
    elif pref_cache is not None:
        prefiltered = pd.read_parquet(pref_cache)
        note = f"cached {pref_cache.name}"
    elif pref_decisions is not None:
        # decisions log has no bodies — join its kept ids back onto `cleaned`
        dec = pd.read_parquet(pref_decisions)
        kept = set(dec.loc[dec["kept"].astype(bool), "article_id"].astype(str))
        prefiltered = cleaned[cleaned["article_id"].astype(str).isin(kept)].copy()
        note = f"rebuilt from {pref_decisions.name} ({len(kept):,} kept ids) ⋈ cleaned"
    else:
        prefiltered = cleaned.copy()
        note = "prefilter OFF — passthrough (NOT a real prefilter)"
    st.set_out(len(prefiltered), note=note)

_src = (pref_cache.name if pref_cache is not None else
        (pref_decisions.name + " ⋈ cleaned" if pref_decisions is not None else "computed/passthrough"))
print(f"prefilter source: {_src}")
_require_text(prefiltered, "prefilter survivors")   # must carry bodies for Stage 6
# The prefilter is meant to cut ~75-95% of volume. If it barely cut, it didn't
# really run — downstream stages would then process the whole corpus.
_kept_frac = len(prefiltered) / max(len(cleaned), 1)
if _kept_frac > 0.5:
    print(f"!!  prefilter kept {_kept_frac:.0%} of input ({len(prefiltered):,}/{len(cleaned):,}) — "
          f"expected ~5-25%.\n    Stage 2 likely passed through rather than filtering. Check that "
          f"a *02b_prefilter* parquet exists under data/staging/, or set "
          f"CFG['force']['prefilter']=True to compute it.")

explore(prefiltered, "prefilter survivors")

# %% [markdown]
# ## Model inference wrappers (relevance / event-type)
#
# Thin wrappers over the trained artifacts. Both batch on GPU. If a model
# directory is missing, its stage degrades gracefully (keeps everything and warns
# rather than crashing the run).

# %%
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def _text_of(df):
    """title + body → the document text each classifier was trained on.
    Position-based (not index-aligned) — prefilter returns a non-reset index."""
    title = df["title"].fillna("").astype(str).tolist() if "title" in df.columns else [""] * len(df)
    body_col = next((c for c in ("body", "text", "content", "article_text") if c in df.columns), None)
    body = df[body_col].fillna("").astype(str).tolist() if body_col else [""] * len(df)
    return [(f"{t}. {b}" if t else b).strip() for t, b in zip(title, body)]

def _load_clf(model_dir):
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval().to(DEVICE)
    return tok, mdl

@torch.no_grad()
def _logits(tok, mdl, texts, batch=64, max_length=256):
    out = []
    from tqdm.auto import tqdm
    for s in tqdm(range(0, len(texts), batch), desc="score", leave=False):
        enc = tok(texts[s:s + batch], return_tensors="pt", truncation=True,
                  max_length=max_length, padding=True).to(DEVICE)
        out.append(mdl(**enc).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))

REL_DIR = MODELS / "relevance" / "xlmr_relevance"
ET_DIR = MODELS / "event_type" / "xlmr_event_type"
ET_LABELS = ["accident", "disaster", "crime"]

# %% [markdown]
# ## Stage 3 — relevance gate (nb13) — refine 46k → the docs worth extracting
#
# Loads `relevance_scores.parquet` if it already exists; otherwise scores every
# prefilter survivor with the trained gate at its recall-floor threshold.

# %%
rel_cache = PROCESSED / "relevance_scores.parquet"

with Stage("Stage 3 · relevance gate", n_in=len(prefiltered)) as st:
    if CFG["run"]["relevance"] and (CFG["force"]["relevance"] or not rel_cache.exists()):
        assert REL_DIR.exists(), f"relevance model missing at {REL_DIR} (run notebook 13)"
        thr = json.load(open(REL_DIR / "relevance_threshold.json"))["threshold"]
        rtok, rmdl = _load_clf(REL_DIR)
        rel_logits = _logits(rtok, rmdl, _text_of(prefiltered))
        p_rel = torch.softmax(torch.tensor(rel_logits), -1)[:, 1].numpy()   # P(relevant)
        rel_scores = pd.DataFrame({"article_id": prefiltered["article_id"].astype(str),
                                   "p_relevant": p_rel, "is_relevant": p_rel >= thr})
        rel_scores.to_parquet(rel_cache, index=False)
        note = f"scored @thr {thr:.3f}"
    else:
        rel_scores = pd.read_parquet(rel_cache)
        rel_scores["article_id"] = rel_scores["article_id"].astype(str)
        note = f"cached {rel_cache.name}"

    # Coverage guard — a cached score file built from a DIFFERENT (smaller) input
    # set silently drops every unscored article via the isin() below, which reads
    # as a huge "cut" when it's really "never scored". Fail loudly instead.
    pre_ids = set(prefiltered["article_id"].astype(str))
    scored_ids = set(rel_scores["article_id"].astype(str))
    unscored = pre_ids - scored_ids
    if unscored:
        print(f"\n!!  COVERAGE GAP: {len(unscored):,} of {len(pre_ids):,} articles entering "
              f"Stage 3 have no relevance score.\n"
              f"    {rel_cache.name} covers {len(scored_ids):,} ids (from an earlier, smaller run).\n"
              f"    They would be dropped silently. Fix one of:\n"
              f"      • CFG['force']['relevance']=True  → rescore this input set (GPU cost), or\n"
              f"      • fix Stage 2 so the input really is the ~46k prefilter set.")
        assert CFG.get("allow_coverage_gap"), (
            f"Stage 3 relevance cache covers {len(scored_ids):,}/{len(pre_ids):,} articles. "
            f"Set CFG['force']['relevance']=True to rescore, or CFG['allow_coverage_gap']=True "
            f"to intentionally proceed on the scored subset only.")
        note += f" | {len(unscored):,} unscored dropped"

    kept_ids = set(rel_scores.loc[rel_scores["is_relevant"], "article_id"].astype(str))
    relevant = prefiltered[prefiltered["article_id"].astype(str).isin(kept_ids)].copy()
    st.set_out(len(relevant), note=note)

_scored_in = len(pre_ids & scored_ids)
print(f"relevant: {len(relevant):,} / {_scored_in:,} scored "
      f"({100 * len(relevant) / max(_scored_in, 1):.1f}%)   [entered stage: {len(prefiltered):,}]")
_join_cols = [c for c in ("article_id", "title", "source") if c in prefiltered.columns]
_join = prefiltered[_join_cols].copy()
_join["article_id"] = _join["article_id"].astype(str)
explore(rel_scores.merge(_join, on="article_id", how="left"),
        "relevance scores", dist_cols=("is_relevant",))

# %% [markdown]
# ## Stage 4 — event-type router (nb10) — multi-label accident/disaster/crime

# %%
et_cache = PROCESSED / "event_type_scores.parquet"

with Stage("Stage 4 · event-type", n_in=len(relevant)) as st:
    if CFG["run"]["event_type"] and (CFG["force"]["event_type"] or not et_cache.exists()):
        assert ET_DIR.exists(), f"event-type model missing at {ET_DIR} (run notebook 10)"
        et_thr = json.load(open(ET_DIR / "event_type_thresholds.json"))
        ttok, tmdl = _load_clf(ET_DIR)
        logits = _logits(ttok, tmdl, _text_of(relevant))
        probs = 1 / (1 + np.exp(-logits))                     # sigmoid (multi-label)
        thr_vec = np.array([et_thr[l] for l in ET_LABELS])
        fired = probs >= thr_vec
        et_scores = pd.DataFrame({"article_id": relevant["article_id"].astype(str)})
        for i, l in enumerate(ET_LABELS):
            et_scores[f"p_{l}"] = probs[:, i]
        et_scores["predicted_types"] = [[ET_LABELS[i] for i in np.where(r)[0]] for r in fired]
        et_scores["is_event"] = fired.any(1)
        et_scores.to_parquet(et_cache, index=False)
        note = "scored"
    else:
        et_scores = pd.read_parquet(et_cache)
        et_scores["article_id"] = et_scores["article_id"].astype(str)
        et_scores = et_scores[et_scores["article_id"].isin(set(relevant["article_id"].astype(str)))]
        note = f"cached {et_cache.name}"
    typed = et_scores[et_scores["is_event"]].copy()
    st.set_out(len(typed), note=note)

from collections import Counter
per_type = Counter(t for row in typed["predicted_types"] for t in row)
print("per-type volume:", dict(per_type))
explore(typed, "typed events", dist_cols=())

# %% [markdown]
# ## Extraction chain (NER → RE → KG → JSON), ported from notebook 07
#
# The proven end-to-end extractor: Bangla-aware sentence split, model NER +
# dictionary fill + adjacent-merge, rule + model relation extraction, gazetteer
# KG validation, config-driven event JSON. Loaded once; used by Stage 6.

# %%
NER_DIR = MODELS / "ner" / "xlmr_generic_ner"
RE_DIR = MODELS / "re" / "xlmr_generic_re"

def norm(s):
    return unicodedata.normalize("NFC", str(s))

_device_idx = 0 if DEVICE == "cuda" else -1
ner_pipe = re_model = re_tokenizer = None
import re as _re
try:
    from transformers import pipeline
    ner_pipe = pipeline("token-classification", model=str(NER_DIR), tokenizer=str(NER_DIR),
                        aggregation_strategy="first", device=_device_idx)
    print("NER model loaded")
except Exception as exc:
    print(f"WARNING: NER model unavailable ({exc}) — dictionary fallback only")
try:
    re_tokenizer = AutoTokenizer.from_pretrained(str(RE_DIR))
    re_model = AutoModelForSequenceClassification.from_pretrained(str(RE_DIR)).eval()
    if DEVICE == "cuda":
        re_model.cuda()
    print("RE model loaded")
except Exception as exc:
    print(f"WARNING: RE model unavailable ({exc}) — rule-based RE only")

EVENT_SCHEMA = {
    "accident": {"triggers": ["সংঘর্ষ", "দুর্ঘটনা", "ধাক্কা", "নিহত", "accident", "collision", "crash"],
                 "attributes": {"deaths": "HAS_DEATH_COUNT", "injuries": "HAS_INJURY_COUNT",
                                "vehicles": "INVOLVES_VEHICLE"}},
    "crime": {"triggers": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "গ্রেপ্তার", "মাদক",
                           "murder", "theft", "robbery", "arrest", "rape"],
              "attributes": {"crime_type": "HAS_CRIME_TYPE", "arrested_by": "ARRESTED_BY",
                             "deaths": "HAS_DEATH_COUNT"}},
    "disaster": {"triggers": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন",
                             "flood", "cyclone", "fire", "earthquake"],
                 "attributes": {"disaster_type": "HAS_DISASTER_TYPE", "deaths": "HAS_DEATH_COUNT",
                                "affected": "HAS_AFFECTED_COUNT", "damaged": "HAS_DAMAGE_COUNT"}},
}
SENT_SPLIT = _re.compile(r"(?<=[।.!?])\s+")
def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(norm(text)) if s.strip()]

WEAK_DICTS = {
    "VEHICLE": ["বাস", "ট্রাক", "মোটরসাইকেল", "প্রাইভেটকার", "অটোরিকশা", "car", "bus", "truck", "motorcycle"],
    "DISASTER_TYPE": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "নদীভাঙন", "flood", "cyclone", "fire", "earthquake"],
    "CRIME_TYPE": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "প্রতারণা", "মাদক", "murder", "theft", "robbery", "fraud", "drug"],
    "LOCATION": ["ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "সাভার",
                 "Dhaka", "Chattogram", "Sylhet", "Rajshahi", "Khulna", "Barishal", "Rangpur", "Savar"],
}
def ner_dictionary(sentence):
    ents = []
    for etype, entries in WEAK_DICTS.items():
        for entry in entries:
            for m in _re.finditer(_re.escape(entry) + r"[ঀ-৿]{0,3}", sentence, _re.IGNORECASE):
                ents.append({"text": m.group(0), "type": etype, "start": m.start(),
                             "end": m.end(), "score": 0.5})
    return ents
def merge_adjacent(ents, sentence, max_gap=2):
    merged = []
    for e in sorted(ents, key=lambda x: x["start"]):
        if merged and e["type"] == merged[-1]["type"] and 0 <= e["start"] - merged[-1]["end"] <= max_gap:
            prev = merged[-1]
            prev["end"] = max(prev["end"], e["end"])
            prev["score"] = min(prev["score"], e["score"])
            prev["text"] = sentence[prev["start"]:prev["end"]].strip()
        else:
            merged.append({**e, "text": sentence[e["start"]:e["end"]].strip()})
    return [e for e in merged if e["text"]]
def _ner_assemble(sentence, model_out):
    ents = [{"text": e["word"].strip(), "type": e["entity_group"], "start": int(e["start"]),
             "end": int(e["end"]), "score": round(float(e["score"]), 4)} for e in model_out]
    taken = [(e["start"], e["end"]) for e in ents]
    for e in ner_dictionary(sentence):
        if not any(s < e["end"] and e["start"] < t for s, t in taken):
            ents.append(e)
    return merge_adjacent(ents, sentence)

NER_CACHE, RE_CACHE = {}, {}
def ner_predict(sentence):
    if sentence in NER_CACHE:
        return NER_CACHE[sentence]
    model_out = ner_pipe(sentence) if ner_pipe is not None else []
    ents = _ner_assemble(sentence, model_out)
    NER_CACHE[sentence] = ents
    return ents

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BN_WORD_NUM = {"এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6,
               "সাত": 7, "আট": 8, "নয়": 9, "দশ": 10}
def parse_number(tok):
    tok = norm(tok).translate(BN_DIGITS)
    return int(tok) if tok.isdigit() else BN_WORD_NUM.get(tok)
NUM = r"([০-৯\d]+|" + "|".join(BN_WORD_NUM) + r")"
RULES = {
    "deaths": [NUM + r"\s*(?:জন\s*)?(?:নিহত|মারা\s*গেছেন?|প্রাণ\s*হারিয়েছেন?)",
               NUM + r"\s*(?:people\s+)?(?:were\s+|was\s+|are\s+|is\s+)?(?:killed|dead|died)",
               r"(?:death\s+toll|killed|died)[^\d০-৯]{0,20}" + NUM],
    "injuries": [NUM + r"\s*(?:জন\s*)?আহত", NUM + r"\s*(?:people\s+|others\s+)?(?:were\s+|was\s+)?injured",
                 r"(?:injured|hurt)[^\d০-৯]{0,20}" + NUM],
    "affected": [NUM + r"\s*(?:জন|পরিবার)?\s*ক্ষতিগ্রস্ত",
                 NUM + r"\s*(?:people\s+|families\s+)?(?:were\s+|was\s+)?affected"],
}
def apply_rules(sentence):
    out = {}
    for field, patterns in RULES.items():
        for pat in patterns:
            m = _re.search(pat, sentence, _re.IGNORECASE)
            if m:
                val = parse_number(m.group(1))
                if val is not None:
                    out[field] = val
                    break
    return out

# event typing prefers the Stage-4 classifier output (built below in Stage 6)
CLASSIFIER_TYPE = {}
def detect_event_type(text, article_id=""):
    if article_id in CLASSIFIER_TYPE:
        return CLASSIFIER_TYPE[article_id], 1
    scores = {et: sum(text.count(t) for t in cfg["triggers"]) for et, cfg in EVENT_SCHEMA.items()}
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] > 0 else (None, 0)
def find_trigger(sentence, event_type):
    for trig in EVENT_SCHEMA[event_type]["triggers"]:
        m = _re.search(_re.escape(trig) + r"[^\s।,.!?]*", sentence)
        if m:
            return m.group(0)
    return None
TYPE2REL = {"LOCATION": "OCCURRED_IN", "DATE": "OCCURRED_ON", "VEHICLE": "INVOLVES_VEHICLE",
            "PERSON": "INVOLVES_PERSON", "ORG": "INVOLVES_ORG", "CRIME_TYPE": "HAS_CRIME_TYPE",
            "DISASTER_TYPE": "HAS_DISASTER_TYPE"}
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
    if key in RE_CACHE:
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

KG_TRIPLES = MODELS / "kg" / "kg_triples.csv"
known_entities = set()
if KG_TRIPLES.exists():
    _kg = pd.read_csv(KG_TRIPLES)
    known_entities = set(_kg.subject) | set(_kg.object)
    print(f"KG loaded: {len(known_entities):,} known entities")
else:
    print("no KG yet (run notebook 06) — validation boost disabled")
def kg_validate(relations):
    for r in relations:
        if r["tail"] in known_entities:
            r["score"] = round(min(1.0, r["score"] + 0.15), 4)
            r["kg_validated"] = True
    return relations

def extract_event(article, article_id="", source="", published_at=""):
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
    if event_type:
        for attr, rel_name in EVENT_SCHEMA[event_type]["attributes"].items():
            vals = [r["tail"] for r in all_relations if r["relation"] == rel_name]
            if vals and attr not in attributes:
                attributes[attr] = vals[0] if len(vals) == 1 else vals
    def uniq(seq):
        return sorted({s for s in seq})
    lang = "bn" if _re.search(r"[ঀ-৿]", text) else "en"
    n_signals = len(all_relations) + len(attributes)
    return {
        "event_id": f"evt_{abs(hash(text)) % 10**10}", "article_id": article_id,
        "domain": "public_safety", "event_type": event_type or "unknown",
        "title": sentences[0][:120] if sentences else "",
        "summary": " ".join(evidence[:2])[:400], "language": lang, "source": source,
        "published_at": published_at,
        "locations": uniq(e["text"] for e in all_entities if e["type"] == "LOCATION"),
        "persons": uniq(e["text"] for e in all_entities if e["type"] == "PERSON"),
        "organizations": uniq(e["text"] for e in all_entities if e["type"] == "ORG"),
        "dates": uniq(e["text"] for e in all_entities if e["type"] == "DATE"),
        "entities": [{k: e[k] for k in ("text", "type", "score")} for e in all_entities],
        "relations": all_relations, "attributes": attributes,
        "evidence_sentences": evidence[:5],
        "confidence": round(min(1.0, 0.3 + 0.1 * min(n_signals, 6) + 0.1 * min(trigger_hits, 1)), 2),
    }
print("extraction chain ready")

# %% [markdown]
# ## Build the extract work-list (typed articles + their text)
#
# Join the typed article ids (Stage 4) back to their bodies, seed
# `CLASSIFIER_TYPE` so the extractor trusts the trained router, and cap with
# `n_limit_extract` for smoke tests.

# %%
text_col = _require_text(relevant, "extract work-list")   # hard-fail on bodyless input
type_map = {r.article_id: (list(r.predicted_types) or []) for r in typed.itertuples(index=False)}
et_prob_cols = [c for c in typed.columns if c.startswith("p_")]
prob_lookup = {r.article_id: {c[2:]: getattr(r, c) for c in et_prob_cols}
               for r in typed.itertuples(index=False)}
for aid, types in type_map.items():
    if types:
        CLASSIFIER_TYPE[aid] = max(types, key=lambda t: prob_lookup.get(aid, {}).get(t, 0))

worklist = relevant[relevant["article_id"].astype(str).isin(set(type_map))].copy()
if CFG["n_limit_extract"]:
    worklist = worklist.head(CFG["n_limit_extract"])
articles = [{"id": str(r["article_id"]),
             "text": ((f"{r.get('title', '') or ''}. " if r.get("title") else "")
                      + str(r[text_col] or "")).strip(),
             "source": str(r.get("source", "")), "published_at": str(r.get("published_at", ""))}
            for _, r in worklist.iterrows()]

_blank = sum(1 for a in articles if not a["text"].strip())
assert articles and _blank / max(len(articles), 1) < 0.5, (
    f"{_blank:,}/{len(articles):,} work-list articles have empty text — aborting before "
    f"Stage 5/6 waste GPU producing empty events.")
_chars = sum(len(a["text"]) for a in articles) / max(len(articles), 1)
print(f"extract work-list: {len(articles):,} typed articles  |  avg {_chars:,.0f} chars, "
      f"{_blank:,} blank")

# %% [markdown]
# ## Stage 5 — evidence selection (nb12) — target-conditioned sentences
#
# For each typed article, rank its sentences against the target attributes of its
# predicted event type (`death_count`, `injury_count`, …). Runs the PyTorch model
# on GPU here (fastest for a bulk pass); the exported INT8 ONNX in
# `evidence_onnx/` is what the FastAPI service in notebook 12 serves on CPU.
# Skipped gracefully if the evidence model is absent.

# %%
EV_DIR = MODELS / "evidence" / "evidence_selector"
EV_ONNX = MODELS / "evidence" / "evidence_onnx"
TARGETS_BY_TYPE = {"accident": ["death_count", "injury_count", "vehicles_involved", "location"],
                   "disaster": ["disaster_type", "death_count", "affected_count", "location"],
                   "crime": ["crime_type", "arrested_by", "location"]}

ev_tok = ev_mdl = None
try:
    ev_tok = AutoTokenizer.from_pretrained(str(EV_ONNX if EV_ONNX.exists() else EV_DIR))
    ev_mdl = AutoModelForSequenceClassification.from_pretrained(str(EV_DIR)).eval().to(DEVICE)
    print("evidence model loaded")
except Exception as exc:
    print(f"WARNING: evidence model unavailable ({exc}) — Stage 5 skipped")

@torch.no_grad()
def _ev_score(conds, sents, batch):
    scores = np.zeros(len(sents), dtype="float32")
    for s in range(0, len(sents), batch):
        enc = ev_tok(conds[s:s + batch], sents[s:s + batch], return_tensors="pt",
                     truncation=True, max_length=192, padding=True).to(DEVICE)
        scores[s:s + batch] = torch.softmax(ev_mdl(**enc).logits, -1)[:, 1].cpu().numpy()
    return scores

def select_evidence(document, target, target_type="ATTRIBUTE", event_type=None, top_k=3):
    sents = document if isinstance(document, list) else split_sentences(document)
    if not sents or ev_mdl is None:
        return []
    cond = f"type: {target_type} | target: {target} | need:  | event: {event_type or ''}"
    scores = _ev_score([cond] * len(sents), sents, CFG["evidence_batch"])
    ranked = sorted(zip(sents, scores), key=lambda x: -x[1])[:top_k]
    return [{"sentence": s, "score": round(float(sc), 4)} for s, sc in ranked]

evidence_rows = []
with Stage("Stage 5 · evidence selection", n_in=len(articles)) as st:
    if CFG["run"]["evidence"] and ev_mdl is not None:
        from tqdm.auto import tqdm
        for a in tqdm(articles, desc="evidence"):
            etype = CLASSIFIER_TYPE.get(a["id"])
            sents = split_sentences(a["text"])
            for tgt in TARGETS_BY_TYPE.get(etype, ["location"]):
                for ev in select_evidence(sents, tgt, "ATTRIBUTE", etype, CFG["evidence_top_k"]):
                    evidence_rows.append({"article_id": a["id"], "event_type": etype,
                                          "target": tgt, **ev})
        note = f"{len(evidence_rows):,} (target,sentence) rows"
    else:
        note = "evidence OFF / model absent"
    st.set_out(len(articles), note=note)

evidence_df = pd.DataFrame(evidence_rows)
if len(evidence_df):
    evidence_df.to_parquet(PROCESSED / "evidence_selected.parquet", index=False)
    explore(evidence_df, "selected evidence", dist_cols=("event_type", "target"))

# %% [markdown]
# ## Stage 6 — extraction (NER → RE → KG → JSON)
#
# GPU-batched: NER + RE are pre-computed for every unique sentence / candidate
# pair up front, then the per-article assembly reads the caches. Output is the
# structured event record per article.

# %%
from tqdm.auto import tqdm
USE_GPU_BATCH = DEVICE == "cuda" and (ner_pipe is not None or re_model is not None)
NER_BATCH, RE_BATCH = 128, 256

def prefill_caches(arts):
    art_sents = [(a, split_sentences(norm(a["text"]))) for a in arts]
    uniq_sents = list({s for _, sents in art_sents for s in sents})
    if ner_pipe is not None and uniq_sents:
        outs = ner_pipe(uniq_sents, batch_size=NER_BATCH)
        for sent, out in tqdm(zip(uniq_sents, outs), total=len(uniq_sents), desc="NER batch"):
            NER_CACHE[sent] = _ner_assemble(sent, out)
    else:
        for sent in uniq_sents:
            NER_CACHE.setdefault(sent, _ner_assemble(sent, []))
    if re_model is None:
        return
    pairs, seen = [], set()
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
                if key in seen or key in RE_CACHE:
                    continue
                seen.add(key)
                marked = _re_mark(sent, trig, ent["text"])
                if marked is None:
                    RE_CACHE[key] = None
                else:
                    pairs.append((key, marked))
    cuda = next(re_model.parameters()).is_cuda
    for s in tqdm(range(0, len(pairs), RE_BATCH), desc="RE batch"):
        chunk = pairs[s:s + RE_BATCH]
        enc = re_tokenizer([m for _, m in chunk], return_tensors="pt",
                           truncation=True, max_length=256, padding=True)
        if cuda:
            enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            probs = re_model(**enc).logits.softmax(-1).cpu().numpy()
        for (key, _), row in zip(chunk, probs):
            i = int(row.argmax())
            RE_CACHE[key] = {"relation": re_model.config.id2label[i], "score": round(float(row[i]), 4)}

results = []
with Stage("Stage 6 · extraction (NER→RE→KG→JSON)", n_in=len(articles)) as st:
    if CFG["run"]["extract"] and articles:
        if USE_GPU_BATCH:
            print(f"GPU batch prefill for {len(articles):,} articles")
            prefill_caches(articles)
        results = [extract_event(a["text"], a["id"], a.get("source", ""), a.get("published_at", ""))
                   for a in tqdm(articles, desc="extract")]
        out_path = ARTIFACTS / "pipeline_extracted_events.jsonl"
        with open(out_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        note = f"→ {out_path.name}"
    else:
        note = "extract OFF / no articles"
    st.set_out(len(results), note=note)

if results:
    print("event types:", dict(Counter(r["event_type"] for r in results)))
    print("\nsample event:\n", json.dumps(results[0], ensure_ascii=False, indent=2)[:1600])

# %% [markdown]
# ## Funnel summary — the whole 765k → … → events, monitored
#
# The `FUNNEL` ledger rendered as a table + bar chart, plus a JSON report to
# `reports/generic/pipeline_funnel.json`. This is the "monitor the pipeline"
# view: rows in/out, % cut, seconds, throughput, peak GPU per stage.

# %%
funnel_df = pd.DataFrame(FUNNEL)
print("\n" + "=" * 72 + "\nPIPELINE FUNNEL\n" + "=" * 72)
display(funnel_df)

total_secs = funnel_df["secs"].sum()
n_top = funnel_df["n_in"].dropna().iloc[0] if funnel_df["n_in"].notna().any() else None
n_bottom = funnel_df["n_out"].dropna().iloc[-1] if funnel_df["n_out"].notna().any() else None
print(f"\ntop {n_top:,}  →  bottom {n_bottom:,}   |   total {total_secs:.0f}s "
      f"({total_secs / 60:.1f} min)")

json.dump({"funnel": FUNNEL, "device": GPU_NAME, "total_secs": round(total_secs, 1),
           "config": CFG}, open(REPORTS / "pipeline_funnel.json", "w"), indent=2)
print(f"wrote {REPORTS / 'pipeline_funnel.json'}")

try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(funnel_df) + 1))
    stages = funnel_df["stage"].tolist()
    outs = funnel_df["n_out"].tolist()
    ax.barh(range(len(stages)), outs, color="#4C78A8")
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xlabel("rows surviving")
    for i, v in enumerate(outs):
        ax.text(v, i, f" {int(v):,}", va="center", fontsize=9)
    ax.set_title("NewsIntel funnel — rows per stage")
    plt.tight_layout()
    plt.show()
except Exception as exc:
    print(f"(chart skipped: {exc})")

# %% [markdown]
# ## Sanity checks

# %%
assert len(FUNNEL) >= 1, "no stages ran"
if n_top and n_bottom:
    assert n_bottom <= n_top, "funnel widened — a stage produced more than it received"

# Output-quality guards — a run that emits N events with nothing in them is a
# failure, not a success. (This is exactly what a bodyless input parquet causes:
# every event_id collapses to hash("") and every field is empty.)
if results:
    n_ent = sum(1 for r in results if len(r["entities"]) > 0)
    n_ev = sum(1 for r in results if len(r["evidence_sentences"]) > 0)
    uniq_ids = len({r["event_id"] for r in results})
    print(f"  entities present : {n_ent:,}/{len(results):,} ({100 * n_ent / len(results):.1f}%)")
    print(f"  evidence present : {n_ev:,}/{len(results):,} ({100 * n_ev / len(results):.1f}%)")
    print(f"  unique event_id  : {uniq_ids:,}")
    assert uniq_ids > 1, "every event_id is identical — article text was empty (bodyless input)"
    assert n_ent / len(results) > 0.1, (
        f"only {100 * n_ent / len(results):.1f}% of events have entities — extraction is degenerate")

print("OK — full pipeline ran end-to-end.")
print(f"  raw {n_top:,} → events {n_bottom if n_bottom is not None else 0:,}")
print(f"  artifacts: {ARTIFACTS/'pipeline_extracted_events.jsonl'}")
print(f"  funnel report: {REPORTS/'pipeline_funnel.json'}")
