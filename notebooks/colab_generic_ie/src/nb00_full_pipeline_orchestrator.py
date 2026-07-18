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

# Apple-Silicon (MPS) shares unified memory with every other app; PyTorch's MPS
# allocator counts all of it against a ~device-size cap and refuses tiny allocs
# once crossed. Lifting the watermark is safe here (inference, bounded batches).
# Must be set BEFORE torch is imported (torch is imported further below).
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

DRIVE_ROOT = "/content/drive/MyDrive"


def _find_local_repo():
    """Walk up from the working dir until a folder holds data/staging."""
    for base in (Path.cwd(), *Path.cwd().parents):
        if (base / "data" / "staging").is_dir():
            return str(base)
    return None


# Path precedence: explicit NEWSINTEL_ROOT → Drive (on Colab) → auto-detected
# local repo (running on a Mac / VS Code). No env var needed locally.
_ON_COLAB = Path("/content").exists()
REPO_DIR = os.environ.get("NEWSINTEL_ROOT")
if not REPO_DIR:
    REPO_DIR = (f"{DRIVE_ROOT}/newsintel-ai" if _ON_COLAB
                else (_find_local_repo() or f"{DRIVE_ROOT}/newsintel-ai"))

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
    # Stage 5 speed knobs. batch is GLOBAL (pairs are flattened across articles),
    # so it can be large: T4 256 · L4 384 · A100 512+ (halve on OOM).
    "evidence_batch": 384,
    "evidence_max_length": 128,   # sentences are short; 128 ≈ 1.4x faster than 192
    "evidence_max_sents": 40,     # cap sentences/article — the tail is rarely evidence
    # Stage 6 speed knobs. T4 128/256 · L4 192/384 · A100 256/512 (halve on OOM).
    "ner_batch": 192,
    "re_batch": 384,
    "re_max_length": 192,         # marked sentences are short; 256 was wasteful
    "extract_max_sents": 40,      # cap sentences/article for NER (matches evidence)
    # Stage 3/4 abort if a cached score file doesn't cover the articles entering
    # the stage (unscored rows would be dropped silently). True = proceed on the
    # scored subset anyway, knowing the funnel counts describe that subset only.
    "allow_coverage_gap": False,
    # Foreign (non-Bangladesh) events are always FLAGGED via `is_foreign`.
    # True also drops them from the output. Off by default — the detector keys
    # off country tokens and misses foreign cities, so dropping loses recall.
    "drop_foreign": False,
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

# Device precedence: NEWSINTEL_DEVICE override → CUDA (Colab) → MPS (Apple
# Silicon) → CPU. Set NEWSINTEL_DEVICE=cpu to force-disable MPS if an op is
# unsupported. fp16 autocast stays CUDA-only; MPS/CPU run fp32.
_forced = os.environ.get("NEWSINTEL_DEVICE", "").strip().lower()
if _forced in ("cuda", "mps", "cpu"):
    DEVICE = _forced
elif torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
GPU_NAME = (torch.cuda.get_device_name(0) if DEVICE == "cuda"
            else "Apple Silicon (MPS)" if DEVICE == "mps" else "cpu")
print(f"device: {DEVICE}  ({GPU_NAME})")
if DEVICE == "cuda":
    _vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM: {_vram:.0f} GB  |  bf16: {torch.cuda.is_bf16_supported()}")
elif DEVICE == "mps":
    print("Apple MPS active (fp32). Good for smoke tests + the light stages.\n"
          "    A FULL 46k extraction is still a GPU-class job — prefer Colab for that;\n"
          "    locally, cap it with CFG['n_limit_extract'] (e.g. 500).")
else:
    print("!!  NO GPU — Stage 3/4/5/6 run model inference and will be ~50-70x slower.\n"
          "    Colab: Runtime → Change runtime type → GPU (T4/L4/A100).\n"
          "    Mac: MPS was not available — check torch>=2 and macOS 12.3+.")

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
    # Dedupe on article_id ONCE here so every downstream stage (relevance,
    # event-type, evidence, extraction) inherits a unique key. Duplicate rows
    # otherwise emit duplicate events — and since the bodies can differ, hash()
    # on text won't collapse them. Keep the longest body per id.
    if "article_id" in prefiltered.columns:
        _before = len(prefiltered)
        _wc = next((c for c in ("word_count",) if c in prefiltered.columns), None)
        if _wc:
            prefiltered = (prefiltered.sort_values(_wc, ascending=False)
                           .drop_duplicates("article_id"))
        else:
            prefiltered = prefiltered.drop_duplicates("article_id")
        prefiltered = prefiltered.reset_index(drop=True)
        if len(prefiltered) < _before:
            note += f" | deduped {_before - len(prefiltered):,} dup article_id(s)"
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
        note = f"cached {et_cache.name}"

    # Coverage guard (same as Stage 3) — a cached score file that predates the
    # current `relevant` set silently drops unscored ids from `typed`, reading as
    # an event-type "cut" when it's really "never scored".
    _rel_ids = set(relevant["article_id"].astype(str))
    _et_ids = set(et_scores["article_id"].astype(str))
    _unscored = _rel_ids - _et_ids
    if _unscored:
        print(f"\n!!  COVERAGE GAP: {len(_unscored):,} of {len(_rel_ids):,} relevant articles "
              f"have no event-type score.\n"
              f"    {et_cache.name} covers {len(_et_ids):,} ids (earlier, smaller run).\n"
              f"    Fix: CFG['force']['event_type']=True to rescore, or "
              f"CFG['allow_coverage_gap']=True to proceed on the scored subset.")
        assert CFG.get("allow_coverage_gap"), (
            f"Stage 4 event-type cache covers {len(_et_ids & _rel_ids):,}/{len(_rel_ids):,} "
            f"relevant articles. Set force.event_type or allow_coverage_gap.")
        note += f" | {len(_unscored):,} unscored dropped"
    et_scores = et_scores[et_scores["article_id"].isin(_rel_ids)]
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

# HF pipeline device: 0 for CUDA, the "mps" string for Apple, -1 for CPU.
_device_idx = 0 if DEVICE == "cuda" else ("mps" if DEVICE == "mps" else -1)
ner_pipe = re_model = re_tokenizer = None
import re as _re
try:
    from transformers import pipeline
    # use_fast is critical for Bengali. With a SLOW tokenizer the pipeline cannot
    # get word_ids and falls back to `is_subword = " " not in sentence[i-1:i+1]`
    # — i.e. it infers word boundaries from SPACES. Bengali words are written
    # without internal spaces and SentencePiece shreds them, so the heuristic
    # misfires and single letters (ভ, ব, ন …) surface as standalone entities.
    _ner_tok = AutoTokenizer.from_pretrained(str(NER_DIR), use_fast=True)
    if not _ner_tok.is_fast:
        print("!!  NER tokenizer is SLOW — expect fragmented Bengali entities.\n"
              "    Re-save it from notebook 03 with a fast tokenizer (tokenizer.json).")
    ner_pipe = pipeline("token-classification", model=str(NER_DIR), tokenizer=_ner_tok,
                        aggregation_strategy="first", device=_device_idx,
                        torch_dtype=torch.float16 if DEVICE == "cuda" else None)
    print(f"NER model loaded ({'fp16' if DEVICE == 'cuda' else 'fp32'}, "
          f"tokenizer fast={_ner_tok.is_fast})")
except Exception as exc:
    print(f"WARNING: NER model unavailable ({exc}) — dictionary fallback only")
try:
    re_tokenizer = AutoTokenizer.from_pretrained(str(RE_DIR))
    re_model = AutoModelForSequenceClassification.from_pretrained(str(RE_DIR)).eval()
    re_model.to(DEVICE)          # cuda / mps / cpu — uniform placement
    print(f"RE model loaded (device={DEVICE})")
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
# Trailing punctuation rides along on model spans ("floods." vs "floods",
# "ট্রাক," vs "ট্রাক") and splits one entity into several surface forms.
_PUNCT = " \t\n।,.;:!?\"'“”‘’()[]{}—–-…"

def _strip_punct_span(e):
    """Trim punctuation off a span, keeping start/end consistent with the text."""
    t = e["text"]
    lead = len(t) - len(t.lstrip(_PUNCT))
    t2 = t.strip(_PUNCT)
    if not t2:
        return None
    e["start"] += lead
    e["end"] = e["start"] + len(t2)
    e["text"] = t2
    return e

def _is_fragment(text, etype):
    """A 1-char span is never a real place/person/org — it's tokenizer debris.
    Numbers are exempt ('৫' is a valid NUMBER)."""
    t = text.strip()
    if not t:
        return True
    if etype in ("NUMBER", "QUANTITY"):
        return False
    return len(t) < 2

def _ner_assemble(sentence, model_out):
    ents = [{"text": e["word"].strip(), "type": e["entity_group"], "start": int(e["start"]),
             "end": int(e["end"]), "score": round(float(e["score"]), 4)} for e in model_out]
    taken = [(e["start"], e["end"]) for e in ents]
    for e in ner_dictionary(sentence):
        if not any(s < e["end"] and e["start"] < t for s, t in taken):
            ents.append(e)
    merged = merge_adjacent(ents, sentence)
    # strip punctuation, THEN drop sub-word debris (merge may legitimately rebuild
    # a word from adjacent fragments — only what survives alone is real debris)
    cleaned = [x for x in (_strip_punct_span(e) for e in merged) if x is not None]
    return [e for e in cleaned if not _is_fragment(e["text"], e["type"])]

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
    # Bengali news puts the toll on EITHER side of the verb: "৩ জন নিহত" (number
    # first) AND "নিহত ২" / "নিহত ২ জন" (keyword first, common in headlines). The
    # number-first patterns run first (more specific); the keyword-first pattern
    # is tight — number must immediately follow নিহত/মৃত্যু — so it can't grab a
    # nearby injury count. (Bug: "নিহত ২" previously fell through → wrong value.)
    "deaths": [NUM + r"\s*(?:জন\s*)?(?:নিহত|মারা\s*গেছেন?|প্রাণ\s*হারিয়েছেন?)",
               NUM + r"\s*(?:people\s+)?(?:were\s+|was\s+|are\s+|is\s+)?(?:killed|dead|died)",
               r"(?:death\s+toll|killed|died)[^\d০-৯]{0,20}" + NUM,
               r"(?:নিহত|মৃত্যু|প্রাণহানি)\s*[:\-–]?\s*" + NUM + r"\s*(?:জন)?"],
    "injuries": [NUM + r"\s*(?:জন\s*)?আহত", NUM + r"\s*(?:people\s+|others\s+)?(?:were\s+|was\s+)?injured",
                 r"(?:injured|hurt)[^\d০-৯]{0,20}" + NUM,
                 r"আহত\s*[:\-–]?\s*" + NUM + r"\s*(?:জন)?"],   # keyword-first: "আহত ৫"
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
    enc = {k: v.to(re_model.device) for k, v in enc.items()}   # cuda / mps / cpu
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
    # Match the tail against the KG in BOTH its raw surface AND its canonical form.
    # The KG (nb06, on Drive) may store either script, and the raw Bengali tail
    # (ঢাকার) never matches an English gazetteer entry (Dhaka) without canon.
    # canon_entity/_REL2TYPE are defined further down; both exist by Stage-6 runtime.
    for r in relations:
        cand = {r["tail"], canon_entity(r["tail"], _REL2TYPE.get(r["relation"], ""))}
        if cand & known_entities:
            r["score"] = round(min(1.0, r["score"] + 0.15), 4)
            r["kg_validated"] = True
    return relations

# %% [markdown]
# ## Normalizers — location canonicalization + date resolution
#
# **Locations:** `ঢাকা / ঢাকার / ঢাকায়` are one place in three Bengali case
# forms; left raw they fragment into thousands of singleton "locations". We reuse
# the repo's gazetteer map rather than blind suffix-stripping — `সাভার` (Savar)
# genuinely *ends* in `র`, so stripping it would corrupt the name. Order matters:
# try the full surface first, and only then strip the suffix that
# `normalize_bn_location` leaves behind (`ঢাকার → 'Dhakaর' → 'Dhaka'`).
#
# **Dates:** the NER `DATE` class captures relative expressions (`গতকাল`
# =yesterday, `বুধবার` =Wednesday) and times-of-day (`রাতে` =at night), none of
# which are dates. We resolve what we can against `published_at` and stop
# calling the rest "dates".

# %%
from datetime import timedelta

def _import_location_module():
    """Import newsintel_staging.pipeline.location, installing 3rd-party deps if
    needed. location.py → gazetteer.py → `rapidfuzz` at module level; the helpers
    we use are pure-Python and never fuzzy-match, but the import chain still
    needs the package. Only genuinely-missing PACKAGES are pip-installed —
    never our own repo modules (a stale Drive copy is not a pip problem)."""
    for _ in range(2):
        try:
            import newsintel_staging.pipeline.location as loc
            return loc
        except ModuleNotFoundError as exc:
            pkg = (exc.name or "").split(".")[0]
            if not pkg or pkg == "newsintel_staging":
                raise            # our own module missing → syncing Drive is the fix
            print(f"installing missing package '{pkg}' …")
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
    import newsintel_staging.pipeline.location as loc
    return loc

# Bind each helper INDEPENDENTLY. A Drive copy that predates one function must
# disable only that feature — importing all three in one statement meant a single
# missing name silently discarded the other two (which is what happened: a stale
# location.py without _is_foreign_location also killed location canonicalisation).
_BN_PLACE_MAP, _GAZ_OK = {}, False
def normalize_bn_location(t):
    return t
def _is_foreign_location(t):
    return False
_FOREIGN_OK = False

try:
    _loc = _import_location_module()
    _BN_PLACE_MAP = getattr(_loc, "_BN_PLACE_MAP", {})
    _fn_norm = getattr(_loc, "normalize_bn_location", None)
    _fn_foreign = getattr(_loc, "_is_foreign_location", None)
    if _BN_PLACE_MAP and _fn_norm:
        normalize_bn_location, _GAZ_OK = _fn_norm, True
        print(f"gazetteer map loaded ({len(_BN_PLACE_MAP):,} Bengali place names)")
    else:
        print("!!  location.py lacks _BN_PLACE_MAP/normalize_bn_location — "
              "locations stay RAW (ঢাকার will not collapse to Dhaka). Sync Drive.")
    if _fn_foreign:
        _is_foreign_location, _FOREIGN_OK = _fn_foreign, True
    else:
        print("!!  location.py lacks _is_foreign_location — foreign detection OFF "
              "(is_foreign always False). Your Drive copy is stale; sync newsintel_staging/.")
except Exception as exc:
    print(f"!!  location helpers unavailable ({type(exc).__name__}: {exc}).\n"
          f"    Locations stay RAW and is_foreign is always False.\n"
          f"    Fix: sync newsintel_staging/ to Drive (and pip install rapidfuzz).")

_BN_CHAR = _re.compile(r"[ঀ-৿]")
_BN_TRAIL = _re.compile(r"[ঀ-৿]+$")

def canon_location(text):
    """Bengali/English location surface → canonical English name (or raw)."""
    t = str(text).strip(" ,।-")
    if not t or not _GAZ_OK:
        return t
    if t in _BN_PLACE_MAP:            # exact full match FIRST — protects সাভার→Savar
        return _BN_PLACE_MAP[t]
    if not _BN_CHAR.search(t):        # already English
        return t
    en = normalize_bn_location(t)     # ঢাকার → 'Dhakaর'
    en = _BN_TRAIL.sub("", en).strip()  # strip the leftover case suffix → 'Dhaka'
    return en if en and not _BN_CHAR.search(en) else t

# --- vehicles ---------------------------------------------------------------
# Same disease as locations: ট্রাক / ট্রাকের / ট্রাকটি / ট্রাক, are one truck in
# four Bengali case forms, so `attributes.vehicles` came out as
# ["ট্রেনের","ট্রাক,","ট্রাকের","ট্রাকটি","ট্রেনটির"]. Canonicalise to a base form
# by longest-prefix match against a lexicon (safe: unlike locations there is no
# সাভার-style word that legitimately ends in a case suffix).
VEHICLE_BASES = sorted([
    "মোটরসাইকেল", "মাইক্রোবাস", "প্রাইভেটকার", "অ্যাম্বুলেন্স", "কাভার্ডভ্যান",
    "অটোরিকশা", "বাইসাইকেল", "ট্রাক্টর", "সিএনজি", "পিকআপ", "রিকশা", "নসিমন",
    "ট্রলি", "টেম্পো", "লঞ্চ", "নৌকা", "ভ্যান", "সাইকেল", "বাইক", "লরি",
    "ট্রেন", "ট্রাক", "বাস", "কার",
    "motorcycle", "ambulance", "microbus", "rickshaw", "bicycle", "tractor",
    "pickup", "lorry", "train", "truck", "boat", "bus", "van", "car",
], key=len, reverse=True)

def canon_vehicle(text):
    t = str(text).strip(_PUNCT)
    low = t.lower()
    for base in VEHICLE_BASES:
        if low.startswith(base.lower()):
            return base
    return t

# relation → the entity type of its tail, so attribute values canonicalise too
_REL2TYPE = {v: k for k, v in TYPE2REL.items()}

def canon_entity(text, etype):
    if etype == "LOCATION":
        return canon_location(text)
    if etype == "VEHICLE":
        return canon_vehicle(text)
    return str(text).strip(_PUNCT)

# --- dates -----------------------------------------------------------------
BN_RELATIVE = {"গতকাল": -1, "আজ": 0, "আজকে": 0, "আগামীকাল": 1, "পরশু": -2}
BN_WEEKDAY = {"সোমবার": 0, "মঙ্গলবার": 1, "বুধবার": 2, "বৃহস্পতিবার": 3,
              "শুক্রবার": 4, "শনিবার": 5, "রোববার": 6, "রবিবার": 6}
BN_TIMEOFDAY = ("সকালে", "দুপুরে", "বিকেলে", "সন্ধ্যায়", "রাতে", "ভোরে", "রাত",
                "সকাল", "দুপুর", "বিকেল", "সন্ধ্যা")

def _is_timeofday(m):
    return any(t == m.strip() or m.strip().startswith(t) for t in BN_TIMEOFDAY)

def resolve_date(mention, pub):
    """Relative Bengali date mention + publication date → ISO date, else None."""
    if pub is None:
        return None
    m = str(mention).strip()
    for k, delta in BN_RELATIVE.items():
        if k in m:
            return (pub + timedelta(days=delta)).date().isoformat()
    for k, wd in BN_WEEKDAY.items():
        if k in m:                       # most recent such weekday at/before pub
            return (pub - timedelta(days=(pub.weekday() - wd) % 7)).date().isoformat()
    return None

def _pub_dt(published_at):
    try:
        ts = pd.to_datetime(published_at, errors="coerce", utc=True)
        return None if pd.isna(ts) else ts.tz_localize(None)
    except Exception:
        return None

if _GAZ_OK:
    assert canon_location("ঢাকার") == "Dhaka" and canon_location("ঢাকায়") == "Dhaka"
    assert canon_location("চট্টগ্রামের") == "Chittagong"
    assert canon_location("সাভার") == "Savar", "suffix-strip corrupted a real -র place name"
    print("normalizers ok — ঢাকা/ঢাকার/ঢাকায় → Dhaka, সাভার → Savar preserved")
else:
    print("normalizer self-test SKIPPED — gazetteer unavailable, locations stay raw")

# %%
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
            # canonicalise + dedupe: the raw tails repeat one entity in several
            # case forms (ট্রাক / ট্রাকের / ট্রাকটি → ট্রাক)
            etype_of_tail = _REL2TYPE.get(rel_name, "")
            vals = sorted({canon_entity(r["tail"], etype_of_tail)
                           for r in all_relations if r["relation"] == rel_name} - {""})
            if vals and attr not in attributes:
                attributes[attr] = vals[0] if len(vals) == 1 else vals
    def uniq(seq):
        return sorted({s for s in seq if s})
    lang = "bn" if _re.search(r"[ঀ-৿]", text) else "en"

    # locations: canonical (analysable) + raw surfaces (traceable)
    loc_raw = [e["text"] for e in all_entities if e["type"] == "LOCATION"]
    loc_canon = uniq(canon_location(t) for t in loc_raw)
    # geographic scope: this is a *Bangladesh* public-safety pipeline, but the
    # corpus carries foreign wire stories (e.g. an Indian stampede). Flag rather
    # than drop: the detector keys off country tokens, so it catches
    # India/Pakistan/Myanmar but NOT foreign cities (Kolkata, London).
    # "foreign" = has a foreign location AND no Bangladeshi one.
    foreign_locs = [l for l in loc_canon if _is_foreign_location(l)]
    bd_locs = [l for l in loc_canon if not _is_foreign_location(l)]
    is_foreign = bool(foreign_locs) and not bd_locs
    # dates: split the DATE class into real date mentions vs times-of-day, and
    # resolve the relative ones against the publication date
    date_raw = [e["text"] for e in all_entities if e["type"] == "DATE"]
    pub = _pub_dt(published_at)
    date_mentions = [d for d in date_raw if not _is_timeofday(d)]
    resolved = uniq(r for r in (resolve_date(d, pub) for d in date_mentions) if r)

    # confidence — heuristic, UNCALIBRATED (no labelled eval set yet).
    # v1: 0.3 + 0.1*n_signals …      → 62% of events scored exactly 1.0 (volume, not correctness)
    # v2: 0.5*ner + 0.3*re + 0.2*cov → 49.6% landed in one 0.1-bucket, because the
    #     ner term measured at std 0.071 across 38k events — a near-constant +0.355
    #     offset carrying no information. Dropped it; ner stays in the components
    #     for transparency. re (std 0.302) and attr_coverage (std 0.216) discriminate.
    ner_conf = float(np.mean([e["score"] for e in all_entities])) if all_entities else 0.0
    re_conf = float(np.mean([r["score"] for r in all_relations])) if all_relations else 0.0
    want = EVENT_SCHEMA[event_type]["attributes"] if event_type else {}
    attr_cov = len([k for k in attributes if k in want]) / len(want) if want else 0.0
    confidence = round(0.6 * re_conf + 0.4 * attr_cov, 3)

    # Emit relations with a canonical tail so the rolled-up layers agree
    # (attributes.vehicles ["ট্রাক"] must not sit next to relations tail "ট্রাকের").
    # `tail` becomes canonical; `tail_raw` keeps the surface for traceability.
    rels_out = []
    for r in all_relations:
        c = canon_entity(r["tail"], _REL2TYPE.get(r["relation"], ""))
        rels_out.append({**r, "tail": c, "tail_raw": r["tail"]})

    return {
        "event_id": f"evt_{abs(hash(text)) % 10**10}", "article_id": article_id,
        "domain": "public_safety", "event_type": event_type or "unknown",
        "title": sentences[0][:120] if sentences else "",
        "summary": " ".join(evidence[:2])[:400], "language": lang, "source": source,
        "published_at": published_at,
        "locations": loc_canon,                    # canonical
        "location_mentions": uniq(loc_raw),        # raw surfaces
        "foreign_locations": foreign_locs,
        "is_foreign": is_foreign,                  # non-BD event → filter downstream
        "persons": uniq(canon_entity(e["text"], "PERSON") for e in all_entities if e["type"] == "PERSON"),
        "organizations": uniq(canon_entity(e["text"], "ORG") for e in all_entities if e["type"] == "ORG"),
        "date_mentions": uniq(date_mentions),      # was "dates" — these are surfaces
        "dates_resolved": resolved,                # ISO, relative-to-published_at
        "time_mentions": uniq(d for d in date_raw if _is_timeofday(d)),
        "entities": [{k: e[k] for k in ("text", "type", "score")} for e in all_entities],  # raw spans (traceable)
        "relations": rels_out, "attributes": attributes,
        "evidence_sentences": evidence[:5],
        "confidence": confidence,
        "confidence_components": {"ner": round(ner_conf, 3), "re": round(re_conf, 3),
                                  "attr_coverage": round(attr_cov, 3),
                                  "n_signals": len(all_relations) + len(attributes)},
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

def _cond_of(target, event_type, target_type="ATTRIBUTE", target_description=""):
    return f"type: {target_type} | target: {target} | need: {target_description} | event: {event_type or ''}"

@torch.no_grad()
def _ev_score_all(conds, sents, batch, max_length, desc="evidence"):
    """One batched pass over ALL (condition, sentence) pairs.

    Batching per-article (≈25 rows) leaves the GPU idle; batching globally keeps
    it saturated. Pairs are length-sorted so each batch pads to its own longest
    row instead of the corpus longest — typically a further ~2x.
    """
    from tqdm.auto import tqdm
    n = len(sents)
    scores = np.zeros(n, dtype="float32")
    order = sorted(range(n), key=lambda i: len(sents[i]))
    amp = torch.autocast("cuda", dtype=torch.float16) if DEVICE == "cuda" else _nullctx()
    with amp:
        for s in tqdm(range(0, n, batch), desc=desc):
            idx = order[s:s + batch]
            enc = ev_tok([conds[i] for i in idx], [sents[i] for i in idx], return_tensors="pt",
                         truncation=True, max_length=max_length, padding=True).to(DEVICE)
            p = torch.softmax(ev_mdl(**enc).logits.float(), -1)[:, 1].cpu().numpy()
            scores[idx] = p
    return scores

import contextlib
def _nullctx():
    return contextlib.nullcontext()

def select_evidence(document, target, target_type="ATTRIBUTE", event_type=None, top_k=3):
    """Single-document convenience API (the bulk path below batches globally)."""
    sents = document if isinstance(document, list) else split_sentences(document)
    if not sents or ev_mdl is None:
        return []
    cond = _cond_of(target, event_type, target_type)
    scores = _ev_score_all([cond] * len(sents), sents, CFG["evidence_batch"],
                           CFG["evidence_max_length"], desc="")
    ranked = sorted(zip(sents, scores), key=lambda x: -x[1])[:top_k]
    return [{"sentence": s, "score": round(float(sc), 4)} for s, sc in ranked]

evidence_rows = []
with Stage("Stage 5 · evidence selection", n_in=len(articles)) as st:
    if CFG["run"]["evidence"] and ev_mdl is not None:
        # 1. flatten every (article, target, sentence) into one work-list
        meta, conds, sents_flat = [], [], []
        for a in articles:
            etype = CLASSIFIER_TYPE.get(a["id"])
            sents = split_sentences(a["text"])[:CFG["evidence_max_sents"]]
            for tgt in TARGETS_BY_TYPE.get(etype, ["location"]):
                cond = _cond_of(tgt, etype)
                for sent in sents:
                    meta.append((a["id"], etype, tgt))
                    conds.append(cond)
                    sents_flat.append(sent)
        print(f"evidence pairs: {len(sents_flat):,} "
              f"({len(articles):,} articles × ~{len(sents_flat) / max(len(articles), 1):.1f} pairs)")

        # 2. one big batched pass
        all_scores = _ev_score_all(conds, sents_flat, CFG["evidence_batch"],
                                   CFG["evidence_max_length"])

        # 3. group → top-k per (article, target)
        grouped = {}
        for (aid, etype, tgt), sent, sc in zip(meta, sents_flat, all_scores):
            grouped.setdefault((aid, etype, tgt), []).append((sent, sc))
        for (aid, etype, tgt), lst in grouped.items():
            for sent, sc in sorted(lst, key=lambda x: -x[1])[:CFG["evidence_top_k"]]:
                evidence_rows.append({"article_id": aid, "event_type": etype, "target": tgt,
                                      "sentence": sent, "score": round(float(sc), 4)})
        note = f"{len(sents_flat):,} pairs → {len(evidence_rows):,} rows"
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
USE_GPU_BATCH = DEVICE in ("cuda", "mps") and (ner_pipe is not None or re_model is not None)

def prefill_caches(arts):
    art_sents = [(a, split_sentences(norm(a["text"]))[:CFG["extract_max_sents"]]) for a in arts]
    uniq_sents = list({s for _, sents in art_sents for s in sents})

    if ner_pipe is not None and uniq_sents:
        # Chunk the pipeline ourselves rather than handing it the whole list:
        #  - HF materialises a list input EAGERLY, so a tqdm over zip(sents, outs)
        #    sits at 0/N for the entire run then jumps to 100% (no feedback, looks hung)
        #  - length-sorting pads each batch to its own longest row, not the corpus longest
        order = sorted(range(len(uniq_sents)), key=lambda i: len(uniq_sents[i]))
        B = CFG["ner_batch"]
        amp = torch.autocast("cuda", dtype=torch.float16) if DEVICE == "cuda" else _nullctx()
        with amp:
            for s in tqdm(range(0, len(order), B), desc="NER batch"):
                chunk = [uniq_sents[i] for i in order[s:s + B]]
                for sent, out in zip(chunk, ner_pipe(chunk, batch_size=len(chunk))):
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
    print(f"RE candidate pairs: {len(pairs):,}")
    re_dev = re_model.device
    RB = CFG["re_batch"]
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))   # length-bucket
    amp = torch.autocast("cuda", dtype=torch.float16) if re_dev.type == "cuda" else _nullctx()
    with amp, torch.no_grad():
        for s in tqdm(range(0, len(order), RB), desc="RE batch"):
            chunk = [pairs[i] for i in order[s:s + RB]]
            enc = re_tokenizer([m for _, m in chunk], return_tensors="pt",
                               truncation=True, max_length=CFG["re_max_length"], padding=True)
            enc = {k: v.to(re_dev) for k, v in enc.items()}   # cuda / mps / cpu
            probs = re_model(**enc).logits.float().softmax(-1).cpu().numpy()
            for (key, _), row in zip(chunk, probs):
                i = int(row.argmax())
                RE_CACHE[key] = {"relation": re_model.config.id2label[i],
                                 "score": round(float(row[i]), 4)}

results = []
with Stage("Stage 6 · extraction (NER→RE→KG→JSON)", n_in=len(articles)) as st:
    if CFG["run"]["extract"] and articles:
        if USE_GPU_BATCH:
            print(f"GPU batch prefill for {len(articles):,} articles")
            prefill_caches(articles)
        results = [extract_event(a["text"], a["id"], a.get("source", ""), a.get("published_at", ""))
                   for a in tqdm(articles, desc="extract")]
        _n_foreign = sum(1 for r in results if r["is_foreign"])
        print(f"foreign (non-BD) events: {_n_foreign:,} / {len(results):,} "
              f"({100 * _n_foreign / max(len(results), 1):.2f}%)"
              + (" — dropped" if CFG["drop_foreign"] else " — flagged, kept"))
        if CFG["drop_foreign"]:
            results = [r for r in results if not r["is_foreign"]]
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
# # Output analytics
#
# Quality inspection of the extracted events. These are the checks that catch the
# failure modes this pipeline has actually hit — empty extractions, tokenizer
# debris, un-normalised locations, a saturated confidence score, DATE spans that
# aren't dates. Runs off `results` in memory, or re-reads the JSONL so you can
# open the notebook and analyse a previous run without re-extracting.

# %%
import collections, statistics

EVENTS = results if results else [
    json.loads(l) for l in open(ARTIFACTS / "pipeline_extracted_events.jsonl")
] if (ARTIFACTS / "pipeline_extracted_events.jsonl").exists() else []
print(f"analysing {len(EVENTS):,} events"
      + ("" if results else f"  (re-read from {ARTIFACTS / 'pipeline_extracted_events.jsonl'})"))

def _filled(r, k):
    v = r.get(k)
    return len(v) > 0 if isinstance(v, (list, dict, str)) else bool(v)

# %% [markdown]
# ## Analytics 1 — coverage & fill rates
#
# The single most important table: a field at 0.0% means that stage silently did
# nothing. (A whole run once produced 38k events with every field empty.)

# %%
if EVENTS:
    n = len(EVENTS)
    fields = ["title", "summary", "locations", "location_mentions", "persons",
              "organizations", "date_mentions", "dates_resolved", "time_mentions",
              "entities", "relations", "attributes", "evidence_sentences",
              "source", "published_at"]
    fill = pd.DataFrame([{"field": f, "filled": sum(_filled(r, f) for r in EVENTS)}
                         for f in fields])
    fill["pct"] = (100 * fill["filled"] / n).round(1)
    display(fill)
    print(f"unique article_id: {len({r['article_id'] for r in EVENTS}):,} / {n:,}")
    print(f"unique event_id  : {len({r['event_id'] for r in EVENTS}):,} / {n:,}"
          "   (≈1 means every text was empty!)")
    print("event_type:", dict(collections.Counter(r["event_type"] for r in EVENTS)))
    print("language  :", dict(collections.Counter(r["language"] for r in EVENTS)))

# %% [markdown]
# ## Analytics 2 — entities (incl. the tokenizer-debris check)
#
# `1-char entities` should be ~0%. If it climbs, the NER pipeline fell back to a
# slow tokenizer and is emitting sub-word fragments (ভ, ব, ন …) as entities.

# %%
if EVENTS:
    ents = [(e["text"], e["type"]) for r in EVENTS for e in r["entities"]]
    et = collections.Counter(t for _, t in ents)
    display(pd.DataFrame(et.most_common(), columns=["entity_type", "count"]))
    frag = [t for t, ty in ents if len(t.strip()) < 2 and ty not in ("NUMBER", "QUANTITY")]
    pct = 100 * len(frag) / max(len(ents), 1)
    print(f"total entities: {len(ents):,}   |   per event: "
          f"{statistics.mean([len(r['entities']) for r in EVENTS]):.1f}")
    print(f"1-char debris : {len(frag):,} ({pct:.2f}%)  "
          + ("OK" if pct < 1 else "!! tokenizer fallback — check use_fast/is_fast"))
    if frag:
        print("  examples:", collections.Counter(frag).most_common(8))

# %% [markdown]
# ## Analytics 3 — locations (canonicalisation + geographic scope)
#
# `ঢাকা / ঢাকার / ঢাকায়` are one place in three case forms. The collapse ratio
# shows how much the gazetteer normalisation merged; the singleton share is the
# long tail the district map doesn't cover.

# %%
if EVENTS:
    canon = collections.Counter(l for r in EVENTS for l in r["locations"])
    raw = collections.Counter(l for r in EVENTS for l in r.get("location_mentions", []))
    print(f"distinct raw surfaces : {len(raw):,}" if raw else
          "distinct raw surfaces : n/a (pre-fix run — no location_mentions field)")
    _collapse = (f"({100 * (1 - len(canon) / len(raw)):.1f}% collapsed)" if raw else "")
    print(f"distinct canonical    : {len(canon):,}   {_collapse}")
    single = sum(1 for _, c in canon.items() if c == 1)
    print(f"appearing once        : {single:,} ({100 * single / max(len(canon), 1):.1f}%) "
          f"— tail not in the district map")
    display(pd.DataFrame(canon.most_common(15), columns=["location", "events"]))
    nf = sum(1 for r in EVENTS if r.get("is_foreign"))
    print(f"\nforeign (non-BD) events: {nf:,} ({100 * nf / len(EVENTS):.2f}%)")
    fl = collections.Counter(l for r in EVENTS for l in r.get("foreign_locations", []))
    print("top foreign locations:", fl.most_common(8))
    print("NOTE: detector keys off country tokens — foreign CITIES "
          "(Kolkata, London) are not caught.")
    try:
        import matplotlib.pyplot as plt
        top = canon.most_common(12)[::-1]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh([t[0] for t in top], [t[1] for t in top], color="#4C78A8")
        ax.set_xlabel("events"); ax.set_title("Top canonical locations")
        plt.tight_layout(); plt.show()
    except Exception as exc:
        print(f"(chart skipped: {exc})")

# %% [markdown]
# ## Analytics 4 — relations & attributes

# %%
if EVENTS:
    rel = collections.Counter(x["relation"] for r in EVENTS for x in r["relations"])
    by = collections.Counter(x.get("by") for r in EVENTS for x in r["relations"])
    kgv = sum(1 for r in EVENTS for x in r["relations"] if x.get("kg_validated"))
    display(pd.DataFrame(rel.most_common(), columns=["relation", "count"]))
    print("source:", dict(by), "  kg_validated:", f"{kgv:,}")
    attr = collections.Counter(k for r in EVENTS for k in r["attributes"])
    print("attributes:", dict(attr))

# %% [markdown]
# ## Analytics 5 — confidence (is it a usable signal?)
#
# A healthy score spreads out. If one bucket holds most of the mass the score is
# saturated and can't rank anything — which is exactly what the old
# `0.3 + 0.1*n_signals` formula did (62% of events scored exactly 1.0).

# %%
if EVENTS:
    conf = [r["confidence"] for r in EVENTS]
    print(f"mean {statistics.mean(conf):.3f}  median {statistics.median(conf):.3f}  "
          f"min {min(conf):.3f}  max {max(conf):.3f}  distinct {len(set(conf)):,}")
    top_bucket = collections.Counter(round(c, 1) for c in conf).most_common(1)[0]
    print(f"largest 0.1-bucket: {top_bucket[0]} holds {100 * top_bucket[1] / len(conf):.1f}% "
          + ("OK" if top_bucket[1] / len(conf) < 0.4 else "!! saturated — score can't discriminate"))
    comp = pd.DataFrame([r.get("confidence_components", {}) for r in EVENTS])
    if len(comp):
        display(comp.describe().round(3))
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.hist(conf, bins=40, color="#4C78A8")
        ax.set_xlabel("confidence"); ax.set_ylabel("events")
        ax.set_title("Confidence distribution")
        plt.tight_layout(); plt.show()
    except Exception as exc:
        print(f"(chart skipped: {exc})")

# %% [markdown]
# ## Analytics 6 — dates
#
# How much of the DATE class is actually resolvable. `time_mentions` are the
# spans NER labelled DATE that are really times-of-day (রাতে = at night).

# %%
if EVENTS:
    dm = [d for r in EVENTS for d in r.get("date_mentions", [])]
    dr = [d for r in EVENTS for d in r.get("dates_resolved", [])]
    tm = [d for r in EVENTS for d in r.get("time_mentions", [])]
    with_res = sum(1 for r in EVENTS if len(r.get("dates_resolved", [])) > 0)
    print(f"date mentions : {len(dm):,}")
    print(f"resolved (ISO): {len(dr):,}   events with >=1 resolved date: "
          f"{with_res:,} ({100 * with_res / len(EVENTS):.1f}%)")
    print(f"time-of-day   : {len(tm):,}  (correctly NOT counted as dates)")
    print("top mentions:", collections.Counter(dm).most_common(8))
    print("top times   :", collections.Counter(tm).most_common(5))
    if dr:
        s = pd.to_datetime(pd.Series(dr), errors="coerce")
        print(f"resolved date range: {s.min()} → {s.max()}")

# %% [markdown]
# ## Analytics 7 — worst/best examples to eyeball
#
# Ranking by the recalibrated confidence only means something if the score
# discriminates — read a few from each end and judge for yourself.

# %%
if EVENTS:
    ranked = sorted(EVENTS, key=lambda r: r["confidence"])
    def _brief(r):
        return {"event_type": r["event_type"], "confidence": r["confidence"],
                "title": r["title"][:70], "locations": r["locations"][:3],
                "attributes": r["attributes"],
                "n_entities": len(r["entities"]), "n_relations": len(r["relations"])}
    print("── 3 LOWEST confidence ──")
    for r in ranked[:3]:
        print(json.dumps(_brief(r), ensure_ascii=False))
    print("\n── 3 HIGHEST confidence ──")
    for r in ranked[-3:]:
        print(json.dumps(_brief(r), ensure_ascii=False))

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
