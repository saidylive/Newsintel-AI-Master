# 01 — Repository audit

Audit date: 2026-12-25 (UTC). Method: code reading + executed-notebook mining. Every statement carries a status tag from the owner's taxonomy: **VERIFIED** (observed in a primary artifact in this checkout), **HISTORICAL UNVERIFIED**, **INFERRED**, **MISSING**, **PLANNED**. No number in this audit was reproduced by re-execution: the corpus, the checkpoints and the `reports/` directory are **not** in this checkout (see `17_MISSING_EVIDENCE_REGISTER.md`).

## 1. Identity of what was audited — VERIFIED

| Item | Value |
|---|---|
| Repository | https://github.com/saidylive/Newsintel-AI-Master (`origin`) |
| Audited branch | `masters-project-highlight` |
| Commit | `a34edb49dbd99d6f91d325ebfeccdb3842ba87f3` ("feat: score the distilled bundles into reports/generic/", 2026-08-11) |
| History | 50 commits, 2026-06-07 → 2026-08-11 (inherits the full history of the pre-restructure `newsintel-ai` repo) |
| Working tree at audit start | clean; all audit tooling added afterwards as **new, untracked files** (nothing committed, no existing file edited) |
| Model repositories | `saidylive/newsintel-relevance`, `…-event-type`, `…-evidence`, `…-ner`, `…-re` on Hugging Face (content-hash tags `c549c9b441a7c`, `cf651b4757647`, `c749dd7cf2726`, `c2d3e275106dc`, `c3350e03a50db`) |
| Dataset repository | none. README: "Dataset: Not published" (data-governance doc explains why) |
| Code / model licences | Apache-2.0 (code), CC-BY-NC-4.0 (models) |

**Caveat that matters for citation.** The HF tags are content hashes recorded in `model_registry.yaml` and pinned in `notebooks/kg/08_build_kg_from_hf_models.ipynb`. They could not be dereferenced offline, so the weights behind them were never inspected here. Which training **lineage** (A or B, below) produced each published bundle is the largest open provenance question.

## 2. Size and shape — VERIFIED (line counts by `wc`)

| Area | Files | LOC |
|---|---:|---:|
| `newsintel_staging/` (LLM teacher pipeline, schemas, verification, geo, clustering) | 85 | 16.5k |
| `apps/backend/` (FastAPI, SQLAlchemy, Alembic, Celery) | 123 | 9.3k |
| `ml/` (training, evaluation, preprocessing, inference, publishing) | 63 | 9.2k |
| `apps/frontend/` (Next.js 14, TypeScript) | 60 | 6.6k |
| `pipelines/` | 3 | 1.7k |
| `newsintel_serving/` (torch-free ONNX serving) | 8 | 0.7k |

Tests: `pytest tests newsintel_staging/tests newsintel_serving/tests` in this container (Python 3.13, **no torch, no sentence-transformers, no fastapi**): **385 passed, 8 failed**. The 8 failures are all import errors for optional dependencies (6 × prefilter embedder → `sentence_transformers`; 2 × serving API → `fastapi`), not logic failures. The README badge says "465 passing" (likely includes the backend suite, which was not run here) and CLAUDE.md says "367+": the three numbers describe different scopes and none is reproducible from one command in a minimal environment. **Do not quote a test count in the manuscript without re-running `make test` in a full environment.**

## 3. Implemented research architecture — VERIFIED (code read) unless noted

Two distinct stacks share one repo. The distinction is essential for the paper:

1. **Build-time teacher pipeline** (`newsintel_staging/`, notebooks `notebooks/staging/00…13`): Kaggle CSV/JSON → canonical → clean/dedup → prefilter → LLM **Pass-1** (classification + one verbatim evidence sentence) → filter → LLM **Pass-2** (typed structured event) → span verification → GeoNames location resolution → number normalisation → clustering → evaluation → promotion payload.
2. **Run-time student stack** (`ml/`, `newsintel_serving/`): five `xlm-roberta-base` fine-tunes (detector → event-type → evidence → NER → relation extractor) exported to ONNX and dynamically quantised to INT8 (`quantize_dynamic`, `QInt8`, opset 14, `ml/inference/export_onnx.py:89-101`), served on CPU from a manifest-driven bundle. A registry contract (`newsintel_staging/extract/registry.py` → `model_registry.yaml`, checked by `make registry` and CI) binds training, publishing and serving.

### Pipeline stages and dependencies

```
Kaggle sources ──► 01 canonical (713,239) ──► 02 clean+dedup (685,214) ──► 02b prefilter (46,110)
                                                                              │
                                      03 Pass-1 LLM (10,938 classified) ◄─────┘
                                              │ no_event=34.08%
                                      04 filter (7,210 target articles)
                                              │
              05 accident │ 06 disaster │ 07 crop_report │ 07b crime   (Pass-2 LLM, 9,197 events)
                                              │
                          08 verify (8,935; span-resolution 97.15%)
                                              │
                          09 location (GeoNames) ─ 10 numbers ─ 11 cluster (8,351 incidents)
                                              │
                          12 evaluation ─ 13 promotion payload (PromotionRecord) ─► PostgreSQL

Student path:  article ─► [1 relevance] ─► [2 event_type] ─► [3 evidence] ─► [4 NER] ─► [5 RE] ─► KG
```

### Input / output schemas — VERIFIED

* Canonical article: `data/schemas/canonical_article.schema.json` (`article_id, title, body, url, source, published_at, collected_at, language, body_hash, word_count`; `newsintel_staging/schemas/article.py`).
* Pass-1: `Pass1Output{article_id, no_event, events[Pass1Event{event_type∈{accident,disaster,crop_report,crime}, evidence_text, evidence_field∈{title,body}, confidence∈[0,1]}]}` (`schemas/pass1.py`).
* Pass-2: per-type Pydantic events (`schemas/events.py`): `AccidentEvent{accident_subtype, death_count, injury_count, missing_count, vehicles_involved, location_text, event_date_text, summary, evidence_spans, confidence}`; `DisasterEvent{disaster_subtype, affected_count, death_count, injury_count, displaced_count, damage_amount_text, damage_currency, …}`; `CropReport{crop_name, area_hectares, yield_value, yield_unit, season, production_year, …}`; `CrimeEvent{crime_subtype, victim_count, suspect_count, arrested_count, weapons, …}`. Locations are **free text** (`location_text`) in whatever language the LLM emitted.
* Student outputs: `data/schemas/{event_detection,event_classification,evidence_selection,ner,relation_extraction}_output.schema.json`; promotion record: `schemas/promotion.py`.

## 4. Implemented vs planned

| Capability | Status | Evidence |
|---|---|---|
| Teacher pipeline notebooks 00–13 + resumable drivers | VERIFIED implemented, executed | notebook outputs |
| Five distilled students, ONNX INT8 export, HF publishing | VERIFIED implemented; weights not inspected | code, registry |
| Threshold calibration for relevance/event-type on the INT8 graph | VERIFIED implemented 2026-08-11 | commit 2a7dcde |
| Evaluation of INT8 bundles into `reports/generic/` | VERIFIED implemented; outputs not in checkout | commit a34edb4 |
| ResponseCache, 8b→70b fallback router | Implemented, but **the router was effectively inactive** (2 `pass1_fallback_router` calls; Pass-1 confidences saturated near 1.0) | 99 dashboard output |
| Human gold test set | **MISSING** → tooling now provided (13_GOLD_300_READINESS.md) | — |
| Crop-report student model | **PLANNED / absent** (classifier has 3 labels) | `ml/configs/event_classification.yaml` |
| Semantic dedup before prefilter; Stage C-γ NER hybrid; daily cron; `make import-articles`; relation-triple KG edges | PLANNED (CLAUDE.md "Open work") | CLAUDE.md |
| ONNX latency / throughput benchmark | MISSING → harness provided | evaluation-status.md §8 |
| Per-language metrics for any model except the evidence selector | MISSING | evaluation-status.md §8 |

Stale-documentation warnings found (fix before they leak into the paper): CLAUDE.md says the students "have not been re-exported to ONNX INT8 yet" while the Aug-11 commits score `model_int8.onnx`; CLAUDE.md and README describe the teacher stack as "Groq 8b + 70b fallback", whereas the executed run used mainly local `qwen2.5:7b-instruct` (see `04_SILVER_LABELING_PROTOCOL.md`).

## 5. Software and dependency versions

* Repository requirement: Python ≥ 3.11 (`pyproject.toml`); package version `0.2.0`. ML layer pins are **lower bounds only** (`pydantic>=2.7`, `torch>=2.1`, `transformers>=4.40`, `scikit-learn>=1.4`, `sentence-transformers>=2.6`, `onnxruntime>=1.17`, …). **Only the backend has a lock file** (`apps/backend/uv.lock`); there is **no lock for the training/evaluation stack** → bit-for-bit environment reproduction is impossible from the repo (MISSING).
* Versions actually observed in executed notebooks (VERIFIED): Colab Python 3.12 (`/usr/local/lib/python3.12/dist-packages`), vLLM run on `torch 2.8.0+cu128`, `transformers<4.57`; local runs pandas 3.0.3, kagglehub 1.0.1; training lineage B used `sentence-transformers>=3.0`. The versions used for the five **published** trainings are MISSING.
* Base checkpoint: `xlm-roberta-base`, **no revision pinned** in any training script (MISSING exact revision).

## 6. Reproducibility instructions (what works today)

```bash
git clone https://github.com/saidylive/Newsintel-AI-Master && cd Newsintel-AI-Master
git checkout a34edb49dbd99d6f91d325ebfeccdb3842ba87f3
pip install -e ".[dev]" && pip install -e "apps/backend[dev]"
make test                       # staging + serving + backend suites
make registry                   # registry <-> code consistency
python -m ml.training --list    # entry points; `make train MODEL=event_detection`
```

What does **not** work without the Drive volume: any retraining, any metric regeneration (`make evaluate` needs `models/generic/*` and `data/generic/processed/*`; `eval_bundles.py` needs `data/distill/task{1,2,3}_*.parquet`). `15_REPRODUCIBILITY_GUIDE.md` lists the minimum artifact set and the exact order of commands to regenerate every number in this audit.

## 7. Two lineages of the three document-level classifiers (key audit finding)

| | Lineage **A** ("generic / published") | Lineage **B** ("distill / colab_build_classifiers") |
|---|---|---|
| Code | `ml/training/train_*.py`, `ml/configs/*.yaml`, Colab `notebooks/colab_generic_ie/10–13` | `notebooks/colab/colab_build_classifiers.ipynb`, `notebooks/staging/train_t1_relevance.ipynb` |
| Split | 80/10/10 stratified, seed 13; threshold on validation (`recall_floor` 0.97) | 80/20, `random_state=0`; **no validation set** |
| Documented numbers | relevance F1 0.917 @0.0982; event-type macro-F1 0.884; evidence R@1 0.811 (domain) | relevance macro-F1 0.909; event-type micro-F1 0.962; evidence macro-F1 0.793 |
| Where recorded | README, `evaluation-status.md`, `model_registry.yaml` | executed notebook outputs; commits 2a7dcde/a34edb4 |

`eval_bundles.py` (HEAD) loads bundles from `models/generic/…` (lineage-A paths) but **evaluates them on lineage-B splits** (`data/distill/…`, `random_state=0`). Unless the bundles were in fact trained on those lineage-B splits, the rows it calls "held-out" were not guaranteed unseen. This is an unverified leakage risk and is carried into `11_LEAKAGE_AUDIT.json` as `STRUCTURAL_RISK`.

## 8. Update after the Drive intakes
§7's open question is closed: the published bundles are **lineage A** (`ml/training` split logic reproduces the published test sets). `eval_bundles.py` (HEAD) therefore scores *different* models/datasets than those published (it targets locally re-exported lineage-B bundles). Test status in this container: unchanged (461 pass / 8 env-only failures + 76 new tests). New tooling has now been **run on real data**: `audit_leakage` (relevance), `e2e_v2` (full 7,012-article run), `bench_inference` (5 INT8 bundles). See `22_ROOT_FOLDER_INTAKE.md`.
