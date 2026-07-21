# newsintel_serving — CPU/ONNX online event extraction

The **online** counterpart to the batch orchestrator (`notebooks/colab_generic_ie/00`).
Pulls a **pinned** model bundle, loads it torch-free via `onnxruntime`, and runs
the funnel for one document reusing the shared `newsintel_staging.extract` logic —
no forked extraction code.

```
POST /extract {text}
  → relevance gate (nb13)        p >= threshold?         ─ no → {relevant:false}
  → event-type router (nb10)     any type fired?         ─ no → {is_event:false}
  → NER (nb03) → RE (nb05) → KG validate → event JSON
  → (optional) evidence (nb12)
```

## The seam

Serving **never imports training code**. It reads each model's
`model_manifest.json` (written by `scripts/publish_models.py`, see step 2) to
learn the task, labels, thresholds, and decision rule, then loads the INT8 ONNX +
tokenizer. The deterministic assembly (`EventExtractor`) is the *same* library the
notebook drives — batch and online share one spine.

## Run it

```bash
pip install onnxruntime          # the one extra serving dep (not needed for import/tests)

# from local bundles on disk
NEWSINTEL_MODELS_ROOT=/path/to/models/generic \
  uvicorn newsintel_serving.api:app --port 8000

# or from pinned Hugging Face bundles (never floats — revision required)
NEWSINTEL_HF_NAMESPACE=<hf-user> NEWSINTEL_HF_REVISION=<version-sha> \
  uvicorn newsintel_serving.api:app --port 8000
```

```bash
curl -s localhost:8000/extract -H 'content-type: application/json' \
  -d '{"text":"সাভারে বাস-ট্রাকের সংঘর্ষে নিহত ২, আহত ৫।","published_at":"2024-07-10"}'
```

Endpoints: `POST /extract`, `GET /health`, `GET /models`.

## Library use (no server)

```python
from newsintel_serving import ServingPipeline
p = ServingPipeline.from_source(models_root="…/models/generic")     # or namespace=, revision=
p.process(text, article_id="a1", published_at="2024-07-02", with_evidence=False)
```

## Validation

Measured by `scripts/smoke_test_serving.py` against the published INT8 bundles, comparing
serving output to a notebook-00 batch run on the same articles:

| Check | Result |
|---|---|
| Invariants (ONNX graphs run end-to-end) | **PASS** |
| `event_type` agreement vs batch | **40/40 = 100%** |
| `deaths` agreement vs batch | 39/40 = 97.5% (the one diff is the newer count rule being correct) |
| Relevance gating agreement | 40/40 kept — 0 spurious drops |
| Throughput | **~0.4 s/article**, CPU, single process |

Relevance and event-type are numerically exact through INT8 — quantization cost is nil at
the decision level. Two bugs this harness caught before they reached production:

* **Truncated NER spans** — grouping BIO tags at the sub-token level cut Bengali words
  short (`সাভার` → `সা`). Fixed with word-level aggregation (`word_ids` + first-sub-token
  label, matching HF `aggregation_strategy="first"`).
* **Strings in count fields** — the RE model can tag a non-numeric entity
  `HAS_DEATH_COUNT`, putting `deaths: "arrested"` in the output. Counts now coerce to a
  number or are dropped.

## Design notes

- **Pinned, never floating.** A HF source requires an explicit `revision`; the
  loader refuses `main`.
- **Thread-safe.** `process()` builds a fresh `EventExtractor` per request, so the
  per-request event type never leaks across concurrent calls.
- **Graceful degradation.** `relevance`, `event_type`, `ner` are required; `re`
  and `evidence` are optional (rule-based relations / no evidence if absent).
- **Torch-free.** NER spans are rebuilt from the fast tokenizer's offset mapping,
  so only `onnxruntime` + `tokenizers` are needed at serve time — no PyTorch.
- **KG + gazetteer** are data artifacts that ship with the deployment
  (`models/generic/kg/kg_triples.csv`, the bundled `BD.txt`), not HF models.

## Mounting into the FastAPI backend

`backend/app` already imports `newsintel_staging`; it can mount this app or call
`ServingPipeline` directly:

```python
from newsintel_serving.api import app as extractor_app
backend_app.mount("/ml", extractor_app)
```

## License

Code in this package: **Apache-2.0** ([LICENSE](../LICENSE)).
The models it loads: **CC BY-NC 4.0** ([LICENSE-MODELS](../LICENSE-MODELS)) — non-commercial use only.
