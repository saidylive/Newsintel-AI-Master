"""FastAPI serving app — POST /extract, GET /health, GET /models.

Loads the pinned bundles once at startup (local dir or HF revision) and reuses
one ServingPipeline across requests. The pipeline builds a fresh EventExtractor
per request, so it is safe under concurrency.

Configure via env:
    NEWSINTEL_MODELS_ROOT   local models/generic dir (default)
    NEWSINTEL_HF_NAMESPACE  + NEWSINTEL_HF_REVISION   to pull pinned HF bundles
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from .pipeline import ServingPipeline

_pipeline: ServingPipeline | None = None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    if _pipeline is None:                     # tests may have injected one already
        try:
            set_pipeline(_build_from_env())
        except Exception as exc:              # keep /health honest instead of crashing boot
            print(f"serving: pipeline not loaded at startup ({exc})")
    yield


app = FastAPI(title="NewsIntel Event Extractor", version="1.0", lifespan=_lifespan)


class ExtractRequest(BaseModel):
    text: str
    article_id: str = ""
    source: str = ""
    published_at: str = ""
    with_evidence: bool = False


def set_pipeline(pipeline: ServingPipeline) -> None:
    """Inject a pipeline (used by startup and by tests)."""
    global _pipeline
    _pipeline = pipeline


def _build_from_env() -> ServingPipeline:
    ns = os.environ.get("NEWSINTEL_HF_NAMESPACE")
    if ns:
        return ServingPipeline.from_source(namespace=ns, revision=os.environ["NEWSINTEL_HF_REVISION"])
    root = os.environ.get("NEWSINTEL_MODELS_ROOT",
                          os.environ.get("NEWSINTEL_ROOT", "") + "/models/generic")
    return ServingPipeline.from_source(models_root=root)


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if _pipeline is not None else "no_pipeline",
            "pipeline_loaded": _pipeline is not None}


@app.get("/models")
def models() -> dict:
    from newsintel_staging.extract import registry as R
    return {"models": {n: {"task": s.task, "stage": s.stage, "hf_slug": s.hf_slug}
                       for n, s in R.MODEL_SPECS.items()}}


@app.post("/extract")
def extract(req: ExtractRequest) -> dict:
    if _pipeline is None:
        return {"error": "pipeline not loaded — check startup logs / model source"}
    return _pipeline.process(req.text, article_id=req.article_id, source=req.source,
                             published_at=req.published_at, with_evidence=req.with_evidence)
