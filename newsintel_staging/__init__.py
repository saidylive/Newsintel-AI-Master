"""newsintel_staging — research-grade event extraction pipeline.

A self-contained sibling package to ``backend/app`` and ``newsintel_nlp``.
Contains the Pydantic schemas, LLM clients, prompts, and pure-Python
pipeline stage functions that the staging notebooks (``notebooks/staging``)
drive.

The package is intentionally decoupled from ``backend/app``: it does not
import from it and the backend does not import from it. When the pipeline
stabilizes, components will graduate into the backend via a future design
step.
"""

__version__ = "0.0.1"
