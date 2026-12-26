#!/usr/bin/env python
"""Generate revised model cards (research_reports/preprint_v0.4/model_cards/*.md).

Every number is either (a) read from a recorded artifact named in the card, or (b) marked PENDING/BLOCKED.
Run after the FP32-vs-INT8 benchmark (reads research_reports/preprint_v0.4/fp32_vs_int8/summary.json if present)
and after the Colab results are integrated (reads research_reports/preprint_v0.4/retrain_results/*.json if present).
These cards are DRAFTS for the owner: they must not be pushed to Hugging Face without authorisation.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V4 = ROOT / "research_reports/preprint_v0.4"
OUT = V4 / "model_cards"; OUT.mkdir(exist_ok=True)
bench = json.loads((V4 / "fp32_vs_int8/summary.json").read_text()) if (V4 / "fp32_vs_int8/summary.json").exists() else {}
retr = {p.stem: json.loads(p.read_text()) for p in (V4 / "retrain_results").glob("*.json")} if (V4 / "retrain_results").exists() else {}

COMMON_LIMITS = [
    "All training labels are LLM-teacher silver labels, public-benchmark labels or rule-derived labels; **no independent human-annotated NewsIntel gold benchmark exists yet**. Reported scores measure agreement with the reference labels, not accuracy on real news.",
    "Historical metrics below were computed on the original published split, which has measured train-test overlap (see 'Split audit'). They are retained for traceability, not as a claim of generalisation.",
    "Bengali-dominant corpus (about 98.5% Bangla rows) with a handful of source outlets; performance on other outlets, other Bengali varieties or other time periods is unmeasured.",
    "Weights are released for non-commercial research (cc-by-nc-4.0). Source and public-dataset terms are listed in the licence table of the evidence package.",
    "Not an authoritative record of incidents or people; human verification is required before any consequential use.",
]
MODELS = {
    "relevance": dict(repo="saidylive/newsintel-relevance", rev="c549c9b441a7c", task="Binary article relevance gate (relevant public-safety event vs not).",
        inp="title + lead text (max 256 tokens)", out="relevance probability; decision at threshold 0.098166 (highest validation threshold with recall >= 0.97)",
        data="Pass-1 teacher decisions (11,240 articles) + assumed-negative random corpus articles; 80/10/10 stratified split, seed 13.",
        hist="F1 0.9166 (P/R in manifest), ROC-AUC in manifest; original test n=1,124", int8="INT8 F1 0.9155 (recorded), see benchmark below",
        audit="Original test: 9-10 cross-split near-duplicate pairs (0.5%); worst/best-case bound on F1 [0.9139, 0.9314]. Joint split removes cross-task article overlap (0 contaminated articles vs 2,366 in v3).",
        cfg="xlm-roberta-base, 3 epochs, batch 16, lr 2e-5, fp16, seed 13 (from published manifest); class-weighted CE."),
    "event_type": dict(repo="saidylive/newsintel-event-type", rev="cf651b4757647", task="Multi-label event type: accident, disaster, crime (crop reports are NOT supported by this model).",
        inp="title + lead text (max 256 tokens)", out="per-class sigmoid; thresholds accident 0.675, disaster 0.75, crime 0.55",
        data="Pass-1 target types incl. no-event negatives (11,187 rows), seed 13 split.",
        hist="macro-F1 0.8841 (test n=1,119)", int8="INT8 macro-F1 0.8796 (recorded), see benchmark below",
        audit="Two near-duplicate rows in original test; the incident-cluster audit was incomplete in v0.2 and is done in v3/joint (60 incident keys spanning partitions in the original split).",
        cfg="xlm-roberta-base, multi-label BCE, 3 epochs, batch 16, lr 2e-5, seed 13; per-label thresholds tuned on validation."),
    "evidence": dict(repo="saidylive/newsintel-evidence", rev="c749dd7cf2726", task="Target-conditioned evidence sentence selection: (target description, candidate sentence) -> supports / not.",
        inp="text pair: 'type: .. | target: .. | need: .. | event: ..' + sentence (max 192 tokens)", out="evidence score; pooled threshold 0.5; ranking by score within (document, target)",
        data="Silver cited spans + FEVER (CC-BY-SA-3.0/GPL-3.0), HotpotQA (CC-BY-SA-4.0), Re-DocRED (MIT) auxiliary data; document-level split.",
        hist="pooled F1 0.6865 (n=13,469); NewsIntel in-domain F1 0.5961 (n=7,555)", int8="see benchmark below",
        audit="Zero document-id overlap but repeated sentences across documents; leak-filtered pooled F1 0.6601 (n=11,571), news-domain 0.5974 (n=7,479). 564 v3-evidence-test news documents are relevance-train articles (fixed in the joint split).",
        cfg="xlm-roberta-base, 5 epochs, batch 256, lr 5e-5, bf16, max length 192, early stopping patience 2, inverse-source-frequency sampling."),
    "ner": dict(repo="saidylive/newsintel-ner", rev="c2d3e275106dc (registry/Hub main; the Drive manifest string cb9d7a923e269 does not exist on the Hub)", task="Token classification: 11 entity types, 23 BIO tags (Bengali and English).",
        inp="tokenised sentence (max 256 tokens), first-subword labelling", out="BIO tags -> character-offset entities",
        data="WikiANN (licence 'unknown' on its card) + in-domain silver + dictionary rules; MultiCoNER was downloaded but is absent from the recovered test composition.",
        hist="entity exact-span F1 0.8407 (n=6,267 original test)", int8="see benchmark below",
        audit="17.44% of original test sentences duplicate training sentences; sample F1 0.953 on duplicated vs 0.813 on non-duplicated sentences; WikiANN partitions had been pooled and reshuffled (25,633 violations).",
        cfg="xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max length 256, seed 13 (published)."),
    "re": dict(repo="saidylive/newsintel-re", rev="c3350e03a50db", task="Relation classification between a marked entity pair in a sentence (19 labels incl. no-relation).",
        inp="sentence with entity markers (max 256 tokens)", out="softmax over 19 labels",
        data="Public relation corpora (Re-DocRED MIT, SemEval-2010 Task 8: no licence on its card) + silver fields + sampled negatives.",
        hist="macro-F1 0.7820, accuracy in manifest (original test n=12,373)", int8="see benchmark below",
        audit="97.12% of original test pairs share a sentence with training; 17.4% repeat the sentence/head/tail tuple; the historical score is not a sentence-independent evaluation. Five of 19 relations have no test support after regrouping.",
        cfg="xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max length 256, seed 13 (published)."),
}
RETR = {"ner": "ner_v3", "re": "re_v3"}

def bench_section(key):
    r = bench.get(key)
    if not r: return "PENDING: FP32-vs-INT8 benchmark not yet integrated.\n"
    lines = ["| backend | metric | value | n |", "|---|---|---|---|"]
    for b in ("fp32", "int8"):
        x = r.get(b)
        if x:
            m = x["metrics"]; main = next((k for k in ("f1", "macro_f1", "entity_f1", "accuracy") if k in m), list(m)[0])
            lines.append(f"| {b} | {main} | {m[main]} | {x['runtime'].get('n')} |")
    sub = next((r[b]["subsample"] for b in ("fp32", "int8") if r.get(b) and r[b].get("subsample")), None)
    note = f"\nSeeded random subsample of {sub} test rows (seed 13), identical for both backends; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).\n" if sub else "\nFull original test set; CPU, 4 threads. Latency is reported separately in `FP32_VS_INT8_REPORT.md` (INT8 about 19 ms vs FP32 about 54 ms per 128-token input at batch 1).\n"
    return "\n".join(lines) + note

for key, m in MODELS.items():
    rr = retr.get(RETR.get(key, ""), None)
    retrain = ("PENDING: retraining on the leakage-controlled split (see packages) has not produced results." if not rr else
               "Leakage-controlled (v3) retraining results: " + json.dumps(rr.get("headline", rr), ensure_ascii=False)[:600] + "\n\nThe v3 split changes composition as well as duplication, so these numbers are not a controlled causal estimate of leakage removal.")
    card = f"""---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [bn, en]
tags: [newsintel, information-extraction, bangla, weak-supervision]
---
# NewsIntel {key.replace('_', '-')} (DRAFT card, v0.4 evidence package)

**Hub repo:** `{m['repo']}` · **Published revision:** `{m['rev']}` · **Status:** DRAFT; do not publish without the owner's approval.

## Task
{m['task']}

- **Input:** {m['inp']}
- **Output:** {m['out']}
- **Training data:** {m['data']}
- **Training configuration (published):** {m['cfg']}
- **Base checkpoint:** `xlm-roberta-base` (revision not pinned in the original training run; PENDING).

## Metrics (reference-label agreement, original split)
- Historical: {m['hist']}.
- Quantised: {m['int8']}.
- Provenance of reference labels: LLM-teacher silver / public benchmark / rules; **not** human gold.

## Split audit (leakage)
{m['audit']}

## Leakage-controlled retraining
{retrain}

## FP32 (PyTorch) vs INT8 (ONNX Runtime dynamic quantisation), original test set
{bench_section(key)}
## Limitations and intended use
""" + "\n".join(f"- {x}" for x in COMMON_LIMITS) + """

## Evidence
Every number above is traceable to the validation packages (v0.2/v0.3/v0.4); statuses VERIFIED / RECOMPUTED / HISTORICAL / PENDING are defined in `19_MANUSCRIPT_CONTEXT_TRANSFER.md`.
"""
    (OUT / f"{key}.md").write_text(card, encoding="utf-8")
print("wrote", sorted(p.name for p in OUT.glob("*.md")))
