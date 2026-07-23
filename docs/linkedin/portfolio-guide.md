# LinkedIn portfolio guide

How to present NewsIntel AI. Everything here is written to be **defensible** —
a recruiter skims it, an engineer interviews you on it, and the second one will
ask for the number behind every claim.

## Before you post anything

Two gaps will be found if you don't state them first:

1. **Metrics are `[TBD]`.** Fill them from a real evaluation run
   (`make evaluate MODEL=...`) before publishing a single model post. Do not
   estimate, round up, or reuse a number from a different run.
2. **Labels are silver, not gold.** Reported metrics measure agreement with an
   LLM teacher, not accuracy against human ground truth. Say this yourself in
   the post. Stating a limitation before you're asked reads as rigour; being
   caught omitting it reads as the opposite.

## One-line positioning

> NewsIntel AI is an end-to-end multilingual news-intelligence platform that
> turns Bengali and English news into structured events, evidence, entities,
> and relations — powered by five independently published Hugging Face models
> and integrated into a working web application.

Two words in the brief's suggested version are worth dropping until they're
true: **knowledge graphs** are materialised as triples rather than in a graph
database, and there is **no AI copilot / RAG layer** yet. Add them back the day
they ship.

A shorter variant for the profile headline:

> Built a five-model multilingual NLP platform that extracts structured,
> citable events from Bengali and English news — training through deployment.

## What actually makes this stand out

Lead with these, not with the model list. Most portfolio ML projects are one
notebook and one model.

| Point | Why it lands |
|---|---|
| **Five models composed into one pipeline** | Shows system design, not a Kaggle notebook |
| **LLM as teacher, not as product** | Distilled to CPU ONNX INT8 — no per-document API cost, no vendor dependency. This is a real engineering decision with a real trade-off you can defend. |
| **Evidence selection** | The output is *citable*. Most extraction demos cannot show you why they believe something. |
| **A registry contract** | `ml/common/registry.py` → manifest → serving. Explains how you stop training and production drifting apart. |
| **Bengali** | Low-resource multilingual work is genuinely harder and genuinely rarer |
| **It runs** | Backend, frontend, and inference all work end to end |

## Featured section

Four items, in this order:

1. **This repository** — [`Newsintel-AI-Master`](https://github.com/saidylive/Newsintel-AI-Master)
2. **Strongest Hugging Face model** — pick by evaluated metric once metrics
   exist. The NER model is usually the most legible to a general audience.
3. **Live demo** — `[TBD]`. If nothing is deployed, feature a 30-second screen
   recording instead. Do not link a localhost URL or a dead one.
4. **The architecture post** — post #6 below, the one that explains how the
   five models compose.

## Post sequence

Ten posts, one every three or four days. Each stands alone; each links to the
repository and the relevant model.

**Releases** — same skeleton each time: what it does, where it sits in the
pipeline, one honest metric, one honest limitation, links.

1. **Event Detector** — the recall-first gate. Hook: *"the model I tuned to be
   deliberately wrong in one direction."* Explain the recall floor and why a
   dropped document is unrecoverable.
2. **Event Classifier** — multi-label, not multi-class. Hook: a flood that
   sweeps a bus off a road is an accident *and* a disaster. Per-label
   thresholds.
3. **Evidence Selector** — the one non-obvious model. Hook: *"extraction you
   can audit."* Show a screenshot of an extracted field beside its source
   sentence.
4. **Multilingual NER** — 11 entity types across Bengali and English in one
   model. Hook: what XLM-R's shared vocabulary buys you versus one model per
   language.
5. **Relation Extractor** — entities become records. Hook: how *"three"* and
   *"Cox's Bazar"* become `HAS_DEATH_COUNT` and `OCCURRED_IN`.

**System** — these carry the most senior-engineer signal.

6. **How the five models work together.** The strongest post. Lead with the
   funnel diagram from `docs/architecture/ml-pipeline.md`. Explain why five
   models and not one: different granularities, independent thresholds,
   independent iteration, cost, attributable failure.
7. **Backend inference architecture.** The manifest contract. Why the serving
   package is torch-free. How a decision rule defined at training time is the
   same rule production applies.
8. **Frontend evidence and explainability.** Designing a UI that shows *why*.
   Screenshot-led.
9. **Deployment and cost.** The teacher/student split, quantified: LLM cost to
   build the training set versus CPU-only cost to serve. This is the post
   hiring managers remember.
10. **Lessons from building the whole thing.** Silver labels and their ceiling.
    Bengali being harder than English at every stage. Why the registry exists.
    What you would do differently — a gold test set, first.

## Screenshots to prepare

Capture at a consistent width, light mode, with no real personal data on screen.
Store under `docs/screens/`.

- [ ] Homepage / overview dashboard
- [ ] Event exploration with filters
- [ ] **Evidence display** — an extracted field beside its source sentence. The
      single most differentiating screenshot you have; do not skip it.
- [ ] Entity and relation view on an event detail page
- [ ] Architecture diagram (render the Mermaid from `docs/architecture/`)
- [ ] Model evaluation summary (`/ml/reports`)
- [ ] The Hugging Face collection of all five models
- [ ] Knowledge-graph view — `[TBD]`, only once it exists

`docs/screens/1-Dashboard.png` already exists and is a starting point.

## Wording to avoid

| Don't write | Because |
|---|---|
| "state of the art" | You have not benchmarked against a baseline |
| "production-grade" / "production-ready" | The API has no authentication |
| "99% accurate" | Metrics are `[TBD]`, and accuracy is the wrong metric for an imbalanced multi-label task anyway |
| "real-time" | The pipeline is batch |
| "knowledge graph database" | Triples in PostgreSQL, not a graph DB |
| "RAG-powered" | There is no RAG layer yet |
| "trained on 13,674 articles" | 1,741 survived prefiltering; ~6% are positives |

Prefer the specific over the impressive. *"11 entity types across two languages
in one XLM-R model, exported to INT8 ONNX so it serves on CPU"* beats
*"cutting-edge multilingual AI"* with every audience that matters.

## Questions you will be asked

- *Why not one end-to-end model?* → `docs/architecture/ml-pipeline.md`
- *Why not just call GPT per article?* → cost, latency, vendor dependency, and
  reproducibility. Have the per-document numbers ready.
- *How do you know it works?* → be honest: silver labels, no gold test set yet,
  and that is the top item on the roadmap.
- *What's the hardest part?* → Bengali. Weaker teacher labels, weaker public
  corpora, and tokenization that makes context windows behave differently.
- *What would you do next?* → gold test set, then authentication, then the
  graph and RAG layers.
