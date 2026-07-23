"""Smoke + parity harness for the serving pipeline (testable core).

Two checks:

* **invariants** — run built-in demo articles through the pipeline and assert it
  runs end-to-end and produces well-formed events (proves the ONNX backends work).
* **parity** — re-run the SAME articles from a prior notebook-00 run through the
  serving pipeline and diff. Both share ``EventExtractor``, so any disagreement
  isolates to the model backend (ONNX vs torch). High agreement = validated spine.

The CLI wrapper is ``scripts/smoke_test_serving.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

DEMO_ARTICLES = [
    {"id": "demo_bn_accident", "published_at": "2024-07-08",
     "text": "সাভারে ট্রাক ও বাসের সংঘর্ষে ৩ জন নিহত ও পাঁচ জন আহত হয়েছেন। "
             "সোমবার সকালে ঢাকা-আরিচা মহাসড়কে এ দুর্ঘটনা ঘটে।"},
    {"id": "demo_bn_disaster", "published_at": "2024-07-08",
     "text": "চট্টগ্রামে ঘূর্ণিঝড়ে ব্যাপক ক্ষতি হয়েছে। অন্তত ১২ জন নিহত ও "
             "৪ হাজার পরিবার ক্ষতিগ্রস্ত হয়েছে।"},
    {"id": "demo_en_crime", "published_at": "2024-07-08",
     "text": "Police arrested three people in connection with a robbery in Dhaka on Monday."},
]


def _event_of(result: dict) -> dict | None:
    return result.get("event") if result.get("is_event") else None


def run_demo(pipeline) -> dict:
    """Run demo articles; return results + a hard invariant verdict."""
    results = []
    for a in DEMO_ARTICLES:
        try:
            r = pipeline.process(a["text"], article_id=a["id"], published_at=a["published_at"])
        except Exception as exc:                       # a raise here = ONNX path is broken
            results.append({"id": a["id"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        results.append({"id": a["id"], "result": r})

    errored = [r for r in results if "error" in r]
    events = [_event_of(r["result"]) for r in results if "result" in r]
    events = [e for e in events if e]
    passed = not errored and any(len(e.get("entities", [])) > 0 for e in events)
    return {"passed": passed, "n_errors": len(errored), "n_events": len(events),
            "results": results}


def diff_event(serving: dict, notebook: dict) -> dict:
    """Field-level agreement between a serving event and a notebook event."""
    def _num(d, k):
        v = (d.get("attributes") or {}).get(k)
        return v if isinstance(v, int) else None

    def _locset(d):
        return set(d.get("locations") or [])

    sl, nl = _locset(serving), _locset(notebook)
    jac = len(sl & nl) / len(sl | nl) if (sl | nl) else 1.0
    return {
        "event_type_match": serving.get("event_type") == notebook.get("event_type"),
        "deaths_match": _num(serving, "deaths") == _num(notebook, "deaths"),
        "injuries_match": _num(serving, "injuries") == _num(notebook, "injuries"),
        "location_jaccard": round(jac, 3),
        "serving_type": serving.get("event_type"), "notebook_type": notebook.get("event_type"),
    }


def load_bodies(models_root: Path, staging_root: Path) -> dict:
    """article_id → (title+body) text, from the prefilter parquet (matches nb00)."""
    import pandas as pd
    for pat in ("*02b_prefilter_results*.parquet", "*02_cleaned*.parquet"):
        hits = sorted(Path(staging_root).glob(pat))
        hits = [h for h in hits if "decisions" not in h.stem]
        if hits:
            df = pd.read_parquet(hits[0])
            tcol = next((c for c in ("body", "text", "content") if c in df.columns), None)
            out = {}
            for _, r in df.iterrows():
                title = str(r.get("title", "") or "")
                body = str(r[tcol]) if tcol else ""
                out[str(r["article_id"])] = {
                    "text": (f"{title}. {body}" if title else body).strip(),
                    "published_at": str(r.get("published_at", ""))}
            return out
    return {}


def compare_against_jsonl(pipeline, jsonl_path: Path, bodies: dict, limit: int = 50) -> dict:
    """Re-run notebook-00 events through serving and aggregate agreement."""
    nb_events = [json.loads(line) for line in open(jsonl_path)]
    nb_events = [e for e in nb_events if str(e.get("article_id")) in bodies][:limit]

    compared, gated_out, type_ok, deaths_ok, jac_sum = 0, 0, 0, 0, 0.0
    examples = []
    for nb in nb_events:
        aid = str(nb["article_id"])
        body = bodies[aid]
        res = pipeline.process(body["text"], article_id=aid, published_at=body["published_at"])
        sev = _event_of(res)
        if sev is None:                                # serving gated it out
            gated_out += 1
            continue
        d = diff_event(sev, nb)
        compared += 1
        type_ok += d["event_type_match"]
        deaths_ok += d["deaths_match"]
        jac_sum += d["location_jaccard"]
        if len(examples) < 5 and not d["event_type_match"]:
            examples.append({"article_id": aid, **d})
    return {
        "n_notebook_events": len(nb_events), "compared": compared, "gated_out": gated_out,
        "event_type_agreement": round(type_ok / compared, 3) if compared else None,
        "deaths_agreement": round(deaths_ok / compared, 3) if compared else None,
        "location_jaccard_mean": round(jac_sum / compared, 3) if compared else None,
        "type_mismatch_examples": examples,
    }
