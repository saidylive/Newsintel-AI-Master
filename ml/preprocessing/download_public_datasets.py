# %% [markdown]
# # 01 — Setup & Public Dataset Download
#
# **Purpose:** install dependencies, (optionally) mount Google Drive, create the
# project folder layout, and download the public datasets that power the generic
# NER / RE pipeline:
#
# | Dataset | Use | Fallback |
# |---|---|---|
# | WikiANN (bn, en) | generic NER (PER/ORG/LOC) | required — retried once |
# | MultiCoNER v2 (BN, EN) | fine-grained NER | skipped with documented manual download |
# | DocRED / Re-DocRED | relation extraction | SemEval-2010 Task 8 |
# | TACRED | relation extraction | **licensed (LDC)** — SemEval-2010 Task 8 used instead |
# | Wikidata/DBpedia sample | entity linking seeds | small built-in gazetteer placeholder |
#
# Every download is wrapped in `safe_load_dataset` — a missing dataset never
# crashes the notebook, it just logs a warning and records the gap in the
# final report table.

# %%
# Install required libraries (quiet). Safe to re-run.
# fmt: off
REQUIRED = [
    "datasets", "transformers", "evaluate", "seqeval", "scikit-learn",
    "pandas", "numpy", "spacy", "networkx", "pyvis", "tqdm",
    "sentencepiece", "accelerate", "optimum", "onnxruntime",
]
# fmt: on
import subprocess, sys

def pip_install(packages):
    """Install packages quietly; report failures without stopping."""
    for pkg in packages:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg],
                           capture_output=True, text=True)
        status = "ok" if r.returncode == 0 else f"FAILED: {r.stderr.strip()[-200:]}"
        print(f"install {pkg}: {status}")

pip_install(REQUIRED)

# %% [markdown]
# ## Project paths — Drive-synced repo
#
# The NewsIntel repo lives on Google Drive at `MyDrive/newsintel-ai`, so the
# existing pipeline state (staging parquets, LLM call log) is directly
# available. Set `NEWSINTEL_ROOT` to run against a local checkout instead.

# %%
import os
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive"
REPO_DIR = os.environ.get("NEWSINTEL_ROOT", f"{DRIVE_ROOT}/newsintel-ai")
DATA_DIR = f"{REPO_DIR}/data/staging"      # existing pipeline parquets (articles, pass-1/2 events)
LLM_DIR = f"{REPO_DIR}/data/llm_calls"     # llm_calls.jsonl — the LLM teacher log

if REPO_DIR.startswith("/content/drive") and not Path(DRIVE_ROOT).exists():
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:  # not on Colab, or user declined
        print(f"Drive mount unavailable ({exc}); set NEWSINTEL_ROOT to a local path")
        REPO_DIR = "/content/newsintel-ai"
        DATA_DIR, LLM_DIR = f"{REPO_DIR}/data/staging", f"{REPO_DIR}/data/llm_calls"

print("REPO_DIR =", REPO_DIR)

# %% [markdown]
# ## Folder layout
#
# All *new* outputs are namespaced under `generic/` so they never collide with
# the existing staging pipeline's files. Inputs are the repo's own data:
# `data/staging/*.parquet` (articles + pass-2 events) and `data/llm_calls/`.

# %%
ROOT = Path(REPO_DIR)
DIRS = {
    "public": ROOT / "data" / "generic" / "public",       # downloaded public datasets
    "processed": ROOT / "data" / "generic" / "processed",
    "models_ner": ROOT / "models" / "generic" / "ner",
    "models_re": ROOT / "models" / "generic" / "re",
    "models_kg": ROOT / "models" / "generic" / "kg",
    "reports": ROOT / "reports" / "generic",
    "artifacts": ROOT / "artifacts" / "generic",
    "events": ROOT / "data" / "events",                   # optional extra LLM JSON drop-zone
}
for name, p in DIRS.items():
    p.mkdir(parents=True, exist_ok=True)
    print(f"{name:12s} {p}")

staging_parquets = sorted(Path(DATA_DIR).glob("*.parquet")) if Path(DATA_DIR).exists() else []
print(f"\nstaging parquets found: {len(staging_parquets)}")
for p in staging_parquets[:12]:
    print("  ", p.name)
if not staging_parquets:
    print("TODO: no parquets under data/staging/ — sync the repo to Drive, or drop "
          "LLM event JSON into data/events/ so notebooks 02/04 have silver labels.")

# %% [markdown]
# ## Robust dataset loader
#
# `safe_load_dataset` tries `datasets.load_dataset`, retries once with
# `trust_remote_code=True` (needed by some older loaders), and returns `None`
# on failure instead of raising.

# %%
from datasets import load_dataset, DatasetDict

def safe_load_dataset(path, config=None, **kwargs):
    """Load an HF dataset; return None (never raise) if unavailable."""
    for extra in ({}, {"trust_remote_code": True}):
        try:
            ds = load_dataset(path, config, **kwargs, **extra)
            print(f"loaded, {path}" + (f"/{config}" if config else ""))
            return ds
        except Exception as exc:
            last = exc
    print(f"UNAVAILABLE, {path}" + (f"/{config}" if config else "") + f" — {last}")
    return None

def save_and_report(ds, out_dir, name):
    """Persist a DatasetDict to disk and print split sizes + one sample row."""
    if ds is None:
        return {"dataset": name, "status": "unavailable", "rows": 0}
    out = Path(out_dir)
    ds.save_to_disk(str(out))
    rows = {split: len(ds[split]) for split in ds}
    first_split = next(iter(ds))
    print(f"{name}: {rows}")
    print("  sample:", {k: str(v)[:120] for k, v in ds[first_split][0].items()})
    return {"dataset": name, "status": "ok", "rows": sum(rows.values()), "path": str(out)}

report = []

# %% [markdown]
# ## WikiANN — Bangla + English NER

# %%
for lang in ("bn", "en"):
    ds = safe_load_dataset("unimelb-nlp/wikiann", lang)
    if ds is None:  # older hub id
        ds = safe_load_dataset("wikiann", lang)
    report.append(save_and_report(ds, DIRS["public"] / f"wikiann_{lang}", f"wikiann_{lang}"))

# %% [markdown]
# ## MultiCoNER v2 — fine-grained NER
#
# `load_dataset("MultiCoNER/multiconer_v2", ...)` no longer works: the repo
# ships a Python loading script and `datasets` ≥ 3.0 dropped script support
# (`trust_remote_code` is gone). But the raw **`.conll` files are in the repo**
# (`BN-Bangla/bn_train.conll`, `EN-English/en_train.conll`, …), so we fetch
# those directly with `hf_hub_download` and store them for notebook 02 to
# parse. Fully script-free.

# %%
from huggingface_hub import hf_hub_download

MULTICONER_FILES = {  # our lang tag → (repo folder, file prefix)
    "bn": ("BN-Bangla", "bn"),
    "en": ("EN-English", "en"),
}

def download_multiconer(tag, out_dir):
    """Download the 3 CoNLL splits for a language; return sentence counts."""
    folder, prefix = MULTICONER_FILES[tag]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "dev", "test"):
        try:
            src = hf_hub_download(repo_id="MultiCoNER/multiconer_v2",
                                  filename=f"{folder}/{prefix}_{split}.conll",
                                  repo_type="dataset")
        except Exception as exc:
            print(f"UNAVAILABLE, multiconer_{tag}/{split} — {exc}")
            continue
        text = Path(src).read_text(encoding="utf-8")
        (out / f"{prefix}_{split}.conll").write_text(text, encoding="utf-8")
        counts[split] = text.count("\n\n") + (1 if text.strip() else 0)  # blank-line separated
    return counts

for tag in ("bn", "en"):
    out_dir = DIRS["public"] / f"multiconer_{tag}"
    counts = download_multiconer(tag, out_dir)
    if counts:
        print(f"multiconer_{tag}: {counts}")
        first = next(iter(out_dir.glob("*.conll")))
        print("  sample:", first.read_text(encoding="utf-8").splitlines()[:4])
        report.append({"dataset": f"multiconer_{tag}", "status": "ok",
                       "rows": sum(counts.values()), "path": str(out_dir)})
    else:
        report.append({"dataset": f"multiconer_{tag}", "status": "unavailable", "rows": 0})

# %% [markdown]
# ## Relation extraction — DocRED / Re-DocRED, with SemEval fallback
#
# **TACRED note:** TACRED is distributed by LDC under a paid license, so it is
# *not* downloaded here. SemEval-2010 Task 8 is the license-free,
# TACRED-compatible sentence-level fallback.

# %%
docred = safe_load_dataset("thunlp/docred") or safe_load_dataset("docred")
report.append(save_and_report(docred, DIRS["public"] / "docred", "docred"))

if docred is None:
    redocred = safe_load_dataset("tonytan48/Re-DocRED")
    report.append(save_and_report(redocred, DIRS["public"] / "re_docred", "re_docred"))

semeval = (safe_load_dataset("sem_eval_2010_task_8")
           or safe_load_dataset("SemEvalWorkshop/sem_eval_2010_task_8"))
report.append(save_and_report(semeval, DIRS["public"] / "semeval2010_task8", "semeval2010_task8"))

# %% [markdown]
# ## Entity-linking seeds — Wikidata sample / gazetteer placeholder
#
# A full Wikidata dump is far too heavy for Colab. We keep a small built-in
# Bangladesh-centric gazetteer as the placeholder and document the real path:
# use the Wikidata SPARQL endpoint (`https://query.wikidata.org`) or a DBpedia
# spotlight service offline, then drop the results into
# `data/public/wikidata_entities.csv` with columns `name,alias,type,qid`.

# %%
import pandas as pd

GAZETTEER_SEED = [
    # name, alias (bn), type, qid
    ("Dhaka", "ঢাকা", "LOCATION", "Q1354"),
    ("Chattogram", "চট্টগ্রাম", "LOCATION", "Q2113"),
    ("Sylhet", "সিলেট", "LOCATION", "Q2605939"),
    ("Rajshahi", "রাজশাহী", "LOCATION", "Q173731"),
    ("Khulna", "খুলনা", "LOCATION", "Q173967"),
    ("Barishal", "বরিশাল", "LOCATION", "Q503634"),
    ("Rangpur", "রংপুর", "LOCATION", "Q693346"),
    ("Mymensingh", "ময়মনসিংহ", "LOCATION", "Q693725"),
    ("Savar", "সাভার", "LOCATION", "Q2891871"),
    ("Bangladesh Police", "বাংলাদেশ পুলিশ", "ORG", "Q806549"),
    ("RAB", "র‍্যাব", "ORG", "Q2915886"),
    ("Fire Service and Civil Defence", "ফায়ার সার্ভিস", "ORG", "Q5451799"),
]
gaz = pd.DataFrame(GAZETTEER_SEED, columns=["name", "alias", "type", "qid"])
gaz_path = DIRS["public"] / "wikidata_entities.csv"
if not gaz_path.exists():  # don't clobber a real download
    gaz.to_csv(gaz_path, index=False)
print(f"gazetteer seed, {len(gaz)} rows → {gaz_path}")
report.append({"dataset": "wikidata_entities(seed)", "status": "ok", "rows": len(gaz), "path": str(gaz_path)})

# %% [markdown]
# ## Download report

# %%
rep = pd.DataFrame([r for r in report if r])
rep.to_csv(DIRS["reports"] / "01_dataset_download_report.csv", index=False)
rep

# %% [markdown]
# ## Sanity checks

# %%
ok = rep[rep.status == "ok"]
assert (rep.dataset.str.startswith("wikiann") & (rep.status == "ok")).any(), \
    "WikiANN failed for both languages — NER training data is missing. Re-run this cell or check network."
assert ((rep.dataset.isin(["docred", "re_docred", "semeval2010_task8"])) & (rep.status == "ok")).any(), \
    "No RE dataset available — notebook 04 will rely only on NewsIntel silver labels."
print(f"OK — {len(ok)}/{len(rep)} datasets available. Unavailable ones have documented fallbacks above.")
