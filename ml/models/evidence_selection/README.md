# Evidence Selector

**Registry key** `evidence` · **Hugging Face** [`saidylive/newsintel-evidence`](https://huggingface.co/saidylive/newsintel-evidence) · **Stage 3 of 5**

## Purpose

Given a document and an extraction target, rank the sentences that actually
support that target. This is what makes the platform's output **auditable**:
every extracted field can be shown next to the sentence it came from, so a user
can verify a claim rather than trust it.

## Position in the pipeline

```
event classification → [ EVIDENCE SELECTOR ] → NER → relation extraction
                                │
                                └─ top-k sentences per target, cited in the UI
```

It also narrows the input for the two heavier token-level models: NER and RE
run over selected sentences rather than whole articles.

## Input schema

`ml/models/evidence_selection/schema.py::EvidenceInput`

| Field | Type | Notes |
|---|---|---|
| `doc_id` | `str` | Stable article identifier |
| `target` | `str` | What we want evidence for, e.g. `death_count` |
| `sentences` | `list[str]` | Candidates, in document order |
| `top_k` | `int` | How many to return (default 3) |

This is a **text-pair** model: it scores `(target, sentence)`, not the sentence
alone. The same sentence scores differently under different targets — *"at
least three died"* is strong evidence for a death count and weak evidence for a
location. That conditioning is the whole point.

## Output schema

`EvidenceOutput` containing `ScoredSentence` items:

| Field | Type | Notes |
|---|---|---|
| `index` | `int` | Position in the input list |
| `text` | `str` | The sentence |
| `score` | `float` | P(evidence \| target, sentence) |
| `span` | `Span \| None` | Character offsets into the source document |

## Base model

`xlm-roberta-base`. MiniLM was evaluated as the cheaper option and rejected —
it lagged badly on Bengali in side-by-side runs, and Bengali is half the corpus.

## Supported languages

Bengali (`bn`), English (`en`).

## Label taxonomy

`not_evidence`, `evidence` — applied per `(target, sentence)` pair.

## Training entry point

```bash
make train MODEL=evidence_selection
```

Source: [`ml/training/train_evidence_selector.py`](../../training/train_evidence_selector.py)
Dataset construction: [`ml/preprocessing/prepare_evidence_dataset.py`](../../preprocessing/prepare_evidence_dataset.py)

Trained at batch 256 with a linearly scaled learning rate and 6% warmup — the
pairs are short, so throughput, not memory, is the constraint.

## Evaluation entry point

```bash
make evaluate MODEL=evidence_selection
```

Writes `reports/generic/evidence_metrics.json`. Ranking quality matters more
than raw classification here, so report precision@k and MRR alongside F1.

## Configuration

[`ml/configs/evidence_selection.yaml`](../../configs/evidence_selection.yaml)

## Inference example

```python
from newsintel_serving import load_model

selector = load_model("evidence")
out = selector.predict(
    target="death_count",
    sentences=[
        "The highway was closed for four hours.",
        "At least three people died when the bus overturned.",
    ],
    top_k=1,
)
print(out["selected"][0]["text"])
```

## Hugging Face repository

[`saidylive/newsintel-evidence`](https://huggingface.co/saidylive/newsintel-evidence)

## Metrics

On the silver test set. **Two numbers matter here**: the blended set includes
public benchmarks (FEVER, HotpotQA, Re-DocRED) that inflate the headline, so the
newsintel **domain slice** is the honest figure.

| Metric | Blended | Domain (newsintel) |
|---|---:|---:|
| recall@1 | 0.892 | **0.811** |
| recall@3 | 0.874 | 0.775 |
| MRR | 0.938 | 0.889 |
| nDCG@5 | 0.898 | 0.816 |
| classification F1 | 0.687 | 0.596 |

Bengali-only F1 on the domain slice is **0.588** — the concrete cost of the
teacher being weaker on Bengali. Silver labels. Source:
`reports/generic/evidence_metrics.json`. The published manifest still reads
`"metrics": {}`; re-publish to embed these. See
[docs/models/evaluation-status.md](../../../docs/models/evaluation-status.md).

## Limitations

- **Sentence segmentation is upstream and imperfect.** Bengali `।` (danda)
  handling and abbreviation-heavy English both produce bad splits, and a
  mis-split sentence cannot be recovered here.
- **192-token window** per pair. A long sentence with the evidence at the end
  can be truncated.
- **Targets must be drawn from the trained vocabulary.** An unseen target
  string will still produce scores, but they are not meaningful.
- **Selects supporting sentences, not correct ones.** A sentence that supports
  a false claim in the source article will still rank highly. This model
  surfaces provenance; it does not do fact-checking.
