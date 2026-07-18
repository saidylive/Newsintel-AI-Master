"""newsintel_serving — CPU/ONNX online serving for the distilled generic-IE models.

The online counterpart to the batch orchestrator notebook: it pulls a **pinned**
model bundle (local dir or HF revision), loads it torch-free via onnxruntime, and
runs the funnel for one document reusing the shared ``newsintel_staging.extract``
logic. Same spine as batch — no forked extraction code.

    from newsintel_serving import ServingPipeline
    p = ServingPipeline.from_source(models_root="…/models/generic")   # or namespace=+revision=
    result = p.process(article_text, article_id="a1", published_at="2024-07-02")

The FastAPI app lives in ``newsintel_serving.api`` (``uvicorn newsintel_serving.api:app``).
Requires ``onnxruntime`` at deploy (not needed to import this package or run its tests).
"""
from __future__ import annotations

from .pipeline import ServingPipeline

__all__ = ["ServingPipeline"]
