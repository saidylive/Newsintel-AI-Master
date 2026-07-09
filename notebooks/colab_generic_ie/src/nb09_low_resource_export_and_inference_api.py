# %% [markdown]
# # 09 — Low-Resource Export & Inference API
#
# **Purpose:** package everything for CPU deployment:
#
# 1. ONNX export of the NER + RE models (with INT8 dynamic quantization)
# 2. Latency benchmark: PyTorch vs ONNX vs ONNX-INT8
# 3. `inference_api.py` — FastAPI server with `/ner`, `/relation`,
#    `/extract-json`, `/health`
# 4. One downloadable zip: `artifacts/newsintel_generic_extractor.zip`
#
# **No LLM anywhere in this package** — the LLM was only the teacher.

# %%
import json, os, shutil, time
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
NER_DIR = ROOT / "models" / "generic" / "ner" / "xlmr_generic_ner"
RE_DIR = ROOT / "models" / "generic" / "re" / "xlmr_generic_re"
ARTIFACTS = ROOT / "artifacts" / "generic"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
EXPORT = ARTIFACTS / "export"
EXPORT.mkdir(exist_ok=True)

assert NER_DIR.exists(), "run notebook 03 first (NER model missing)"
assert RE_DIR.exists(), "run notebook 05 first (RE model missing)"

# %% [markdown]
# ## ONNX export + INT8 quantization
#
# `optimum` handles the graph export; dynamic INT8 quantization roughly
# halves size and speeds up CPU inference 1.5–3×. Falls back to plain
# PyTorch packaging if ONNX export fails (e.g. version mismatch on Colab).

# %%
def export_onnx(model_dir, task_cls_name, out_dir):
    """Export to ONNX + INT8; returns dict of produced dirs (may be partial)."""
    produced = {}
    try:
        import optimum.onnxruntime as ort_mod
        from optimum.onnxruntime import ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from transformers import AutoTokenizer

        cls = getattr(ort_mod, task_cls_name)
        ort_model = cls.from_pretrained(str(model_dir), export=True)
        ort_model.save_pretrained(str(out_dir))
        AutoTokenizer.from_pretrained(str(model_dir)).save_pretrained(str(out_dir))
        produced["onnx"] = out_dir

        quantizer = ORTQuantizer.from_pretrained(str(out_dir))
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
        int8_dir = Path(str(out_dir) + "_int8")
        quantizer.quantize(save_dir=str(int8_dir), quantization_config=qconfig)
        AutoTokenizer.from_pretrained(str(model_dir)).save_pretrained(str(int8_dir))
        produced["int8"] = int8_dir
    except Exception as exc:
        print(f"ONNX/INT8 export incomplete for {model_dir.name}: {exc}")
    return produced

ner_onnx = export_onnx(NER_DIR, "ORTModelForTokenClassification", EXPORT / "ner_onnx")
re_onnx = export_onnx(RE_DIR, "ORTModelForSequenceClassification", EXPORT / "re_onnx")
print("ner:", {k: str(v) for k, v in ner_onnx.items()})
print("re: ", {k: str(v) for k, v in re_onnx.items()})

# %% [markdown]
# ## Benchmark — PyTorch vs ONNX vs INT8 (CPU)

# %%
import numpy as np
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

BENCH_TEXTS = [
    "সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত ও পাঁচ জন আহত হয়েছেন।",
    "A cyclone hit Chattogram on Sunday, killing 12 people and damaging rice fields.",
    "রাজশাহীতে এ বছর বোরো ধানের উৎপাদন ২০ টন বেড়েছে বলে জানিয়েছে কৃষি বিভাগ।",
] * 4

def bench(pipe, texts, warmup=2, runs=3):
    for t in texts[:warmup]:
        pipe(t)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        for t in texts:
            pipe(t)
        times.append((time.perf_counter() - t0) / len(texts) * 1000)
    return round(float(np.median(times)), 1)

results = {}
tok = AutoTokenizer.from_pretrained(str(NER_DIR))
pt_pipe = pipeline("token-classification", model=str(NER_DIR), tokenizer=tok,
                   aggregation_strategy="simple", device=-1)
results["pytorch_cpu_ms"] = bench(pt_pipe, BENCH_TEXTS)

for tag, key in [("onnx", "onnx_cpu_ms"), ("int8", "onnx_int8_cpu_ms")]:
    if tag in ner_onnx:
        try:
            from optimum.onnxruntime import ORTModelForTokenClassification
            m = ORTModelForTokenClassification.from_pretrained(str(ner_onnx[tag]))
            p = pipeline("token-classification", model=m, tokenizer=tok,
                         aggregation_strategy="simple", device=-1)
            results[key] = bench(p, BENCH_TEXTS)
        except Exception as exc:
            print(f"benchmark {tag} skipped: {exc}")

print("NER per-sentence latency:", results)
REPORTS = ROOT / "reports" / "generic"
REPORTS.mkdir(parents=True, exist_ok=True)
json.dump(results, open(REPORTS / "inference_benchmark.json", "w"), indent=2)

# %% [markdown]
# ## Generate `inference_api.py` (FastAPI)
#
# Written as a standalone file into the export package. Prefers the INT8 ONNX
# model when present, falls back to PyTorch. Run locally with:
# ```bash
# pip install fastapi uvicorn transformers optimum[onnxruntime] torch
# uvicorn inference_api:app --host 0.0.0.0 --port 8000
# ```

# %%
API_CODE = '''"""NewsIntel generic extractor — CPU inference API (no LLM required).

Endpoints: /health, /ner, /relation, /extract-json
Models are loaded from ./models relative to this file (see MODEL_ROOT).
"""
import re
import unicodedata
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

MODEL_ROOT = Path(__file__).parent / "models"
NER_INT8, NER_PT = MODEL_ROOT / "ner_onnx_int8", MODEL_ROOT / "ner"
RE_INT8, RE_PT = MODEL_ROOT / "re_onnx_int8", MODEL_ROOT / "re"

app = FastAPI(title="NewsIntel Generic Extractor", version="1.0")


def _load_ner():
    from transformers import AutoTokenizer, pipeline
    if NER_INT8.exists():
        from optimum.onnxruntime import ORTModelForTokenClassification
        model = ORTModelForTokenClassification.from_pretrained(str(NER_INT8))
        tok = AutoTokenizer.from_pretrained(str(NER_INT8))
        return pipeline("token-classification", model=model, tokenizer=tok,
                        aggregation_strategy="simple", device=-1)
    return pipeline("token-classification", model=str(NER_PT),
                    aggregation_strategy="simple", device=-1)


def _load_re():
    from transformers import AutoTokenizer
    if RE_INT8.exists():
        from optimum.onnxruntime import ORTModelForSequenceClassification
        return (ORTModelForSequenceClassification.from_pretrained(str(RE_INT8)),
                AutoTokenizer.from_pretrained(str(RE_INT8)))
    import torch  # noqa: F401
    from transformers import AutoModelForSequenceClassification
    return (AutoModelForSequenceClassification.from_pretrained(str(RE_PT)).eval(),
            AutoTokenizer.from_pretrained(str(RE_PT)))


ner_pipe = _load_ner()
re_model, re_tok = _load_re()


class TextIn(BaseModel):
    text: str


class RelationIn(BaseModel):
    text: str
    head_text: str
    tail_text: str


@app.get("/health")
def health():
    return {"status": "ok", "ner": "int8" if NER_INT8.exists() else "pytorch",
            "re": "int8" if RE_INT8.exists() else "pytorch"}


@app.post("/ner")
def ner(inp: TextIn):
    ents = [{"text": e["word"].strip(), "type": e["entity_group"],
             "start": int(e["start"]), "end": int(e["end"]),
             "score": round(float(e["score"]), 4)} for e in ner_pipe(inp.text)]
    return {"entities": ents}


@app.post("/relation")
def relation(inp: RelationIn):
    text, hi, ti = inp.text, inp.text.find(inp.head_text), inp.text.find(inp.tail_text)
    if hi < 0 or ti < 0:
        return {"error": "head_text or tail_text not found in text"}
    for start, length, tag in sorted([(hi, len(inp.head_text), "E1"),
                                      (ti, len(inp.tail_text), "E2")], reverse=True):
        text = text[:start] + f"[{tag}] " + text[start:start + length] + f" [/{tag}]" + text[start + length:]
    enc = re_tok(text, return_tensors="pt", truncation=True, max_length=256)
    logits = re_model(**enc).logits
    probs = logits.softmax(-1)[0] if hasattr(logits, "softmax") else __import__("torch").tensor(logits).softmax(-1)[0]
    i = int(probs.argmax())
    return {"relation": re_model.config.id2label[i], "score": round(float(probs[i]), 4)}


SENT_SPLIT = re.compile(r"(?<=[।.!?])\\s+")
EVENT_TRIGGERS = {
    "accident": ["সংঘর্ষ", "দুর্ঘটনা", "ধাক্কা", "accident", "collision", "crash"],
    "crime": ["হত্যা", "চুরি", "ডাকাতি", "ধর্ষণ", "গ্রেপ্তার", "murder", "theft", "robbery", "arrest"],
    "disaster": ["বন্যা", "ঘূর্ণিঝড়", "অগ্নিকাণ্ড", "ভূমিকম্প", "flood", "cyclone", "fire", "earthquake"],
    "crop_report": ["উৎপাদন", "ফলন", "আবাদ", "production", "harvest", "yield"],
}
TYPE2REL = {"LOCATION": "OCCURRED_IN", "DATE": "OCCURRED_ON", "VEHICLE": "INVOLVES_VEHICLE",
            "PERSON": "INVOLVES_PERSON", "ORG": "INVOLVES_ORG", "CROP": "HAS_CROP",
            "CRIME_TYPE": "HAS_CRIME_TYPE", "DISASTER_TYPE": "HAS_DISASTER_TYPE"}


@app.post("/extract-json")
def extract(inp: TextIn):
    text = unicodedata.normalize("NFC", inp.text)
    scores = {et: sum(text.count(t) for t in ts) for et, ts in EVENT_TRIGGERS.items()}
    etype = max(scores, key=scores.get)
    etype = etype if scores[etype] else "unknown"
    entities, relations, evidence = [], [], []
    for sent in SENT_SPLIT.split(text):
        ents = ner(TextIn(text=sent))["entities"]
        if not ents:
            continue
        evidence.append(sent)
        entities += ents
        trig = next((t for t in EVENT_TRIGGERS.get(etype, []) if t in sent), None)
        if trig:
            for e in ents:
                rel = TYPE2REL.get(e["type"])
                if rel:
                    out = relation(RelationIn(text=sent, head_text=trig, tail_text=e["text"]))
                    chosen = out.get("relation") if out.get("relation", "NO_RELATION") != "NO_RELATION" \\
                        and out.get("score", 0) >= 0.6 else rel
                    relations.append({"head": trig, "relation": chosen, "tail": e["text"],
                                      "score": out.get("score", 0.55)})
    lang = "bn" if re.search(r"[ঀ-৿]", text) else "en"
    return {"event_type": etype, "language": lang,
            "locations": sorted({e["text"] for e in entities if e["type"] == "LOCATION"}),
            "persons": sorted({e["text"] for e in entities if e["type"] == "PERSON"}),
            "organizations": sorted({e["text"] for e in entities if e["type"] == "ORG"}),
            "entities": entities, "relations": relations,
            "evidence_sentences": evidence[:5]}
'''

api_path = EXPORT / "inference_api.py"
api_path.write_text(API_CODE)
print(f"wrote {api_path} ({len(API_CODE.splitlines())} lines)")

# %% [markdown]
# ## Assemble the deployable package

# %%
pkg = EXPORT / "package"
if pkg.exists():
    shutil.rmtree(pkg)
(pkg / "models").mkdir(parents=True)

# PyTorch models always included as the safe fallback
shutil.copytree(NER_DIR, pkg / "models" / "ner")
shutil.copytree(RE_DIR, pkg / "models" / "re")
# INT8 ONNX when produced
for tag, src in [("ner_onnx_int8", ner_onnx.get("int8")), ("re_onnx_int8", re_onnx.get("int8"))]:
    if src and Path(src).exists():
        shutil.copytree(src, pkg / "models" / tag)
shutil.copy(api_path, pkg / "inference_api.py")

(pkg / "requirements.txt").write_text(
    "fastapi\nuvicorn\ntransformers>=4.40\ntorch\noptimum[onnxruntime]\nsentencepiece\n")
(pkg / "README.md").write_text(
    "# NewsIntel Generic Extractor\n\n"
    "CPU-only, LLM-free extraction service (NER + RE + event JSON).\n\n"
    "```bash\npip install -r requirements.txt\n"
    "uvicorn inference_api:app --host 0.0.0.0 --port 8000\n```\n\n"
    "Endpoints: `/health`, `/ner`, `/relation`, `/extract-json` (POST, JSON bodies).\n")

zip_path = ARTIFACTS / "newsintel_generic_extractor"
archive = shutil.make_archive(str(zip_path), "zip", str(pkg))
size_mb = Path(archive).stat().st_size / 1e6
print(f"package → {archive} ({size_mb:,.0f} MB)")

# %% [markdown]
# ## Download from Colab

# %%
try:
    from google.colab import files  # type: ignore
    files.download(archive)
except Exception:
    print(f"not on Colab — grab the file at {archive}")

# %% [markdown]
# ## Smoke test the API package (in-process, no server)

# %%
import importlib.util, sys

spec = importlib.util.spec_from_file_location("inference_api", pkg / "inference_api.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["inference_api"] = mod
spec.loader.exec_module(mod)

print(mod.health())
out = mod.extract(mod.TextIn(text="সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত হয়েছেন।"))
print(json.dumps(out, ensure_ascii=False, indent=2)[:800])
assert out["event_type"] == "accident"
print("\nAPI smoke test ok — package is deployable")
