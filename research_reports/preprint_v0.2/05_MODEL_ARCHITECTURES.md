# 05 — Model architectures

Companion: `06_TRAINING_CONFIGS.json` (every hyper-parameter with provenance). Status tags: VERIFIED / HISTORICAL UNVERIFIED / INFERRED / MISSING.

All five students fine-tune **`xlm-roberta-base`** (12-layer, 768-d, 12 heads, 250k-token SentencePiece vocabulary; ≈278 M parameters — INFERRED from the public architecture, not measured here because torch and the checkpoints are absent; the classification heads add < 1 M parameters). The base-model revision is not pinned in any script (MISSING). Training precision bf16 (fp16 fallback) on a Colab-class GPU (L4 24 GB per config comments; INFERRED). Export: legacy `torch.onnx.export` (opset 14, `dynamo=False`) → `onnxruntime.quantization.quantize_dynamic(weight_type=QInt8)` → `model_int8.onnx` (`ml/inference/export_onnx.py:89-101`, VERIFIED).

| # | Model (registry key) | Task / granularity | Head & output rule | Input | Labels | Max len | Parameters |
|---|---|---|---|---|---|---:|---|
| 1 | Event Detector (`relevance`) | document-level binary gate | `XLMRobertaForSequenceClassification`, softmax; `relevant = p ≥ τ` (**not** argmax) | title + lead | `not_relevant`, `relevant` | 256 | ≈278 M (INFERRED) |
| 2 | Event Classifier (`event_type`) | document-level multi-label | sequence-classification head, sigmoid, per-label τ; BCE with capped `pos_weight` | title + lead | `accident`, `disaster`, `crime` (+ "none" = all heads below τ) | 256 | ≈278 M |
| 3 | Evidence Selector (`evidence`) | sentence-level binary score used for top-k ranking | sequence-classification, softmax over 2 | **published model**: (target, sentence) pair (manifest `text-pair`; Drive test file carries target+sentence; INFERRED). The single-sentence input of commit a34edb4 is the lineage-B checkpoint | `not_evidence`, `evidence` | 192 (A) / 128 (B) | ≈278 M |
| 4 | Multilingual NER (`ner`) | token-level BIO | `XLMRobertaForTokenClassification`; argmax per token, `aggregation_strategy='first'` | words (`is_split_into_words`) | 11 types → 23 BIO tags | 256 | ≈277 M |
| 5 | Relation Extractor (`re`) | entity-pair classification | sequence-classification, 19 classes, softmax | sentence with `[E1]…[/E1]`, `[E2]…[/E2]` markers | 19 relations incl. `NO_RELATION` | 256 | ≈278 M |

## Label ontologies — VERIFIED

* **Teacher (Pass-1/2) ontology**: `accident, disaster, crop_report, crime`; subtypes in `schemas/events.py` (accident: …; disaster: flood, cyclone, fire …; crime: murder, rape, robbery, assault, kidnapping, arrest, drug_bust, theft, other).
* **Student event-type ontology**: `accident, disaster, crime` only. **crop_report has no student** (57 articles / 61 events / 60 incidents in the teacher data), so it is an *extension track*, never part of headline student metrics.
* **NER (11)**: PERSON, ORG, LOCATION, DATE, NUMBER, QUANTITY, VEHICLE, CROP, DISASTER_TYPE, CRIME_TYPE, FACILITY (`prepare_ner_dataset.py:43`); label ids follow list order with `O` = 0 and `B-/I-` interleaved.
* **RE (19)**: NO_RELATION, OCCURRED_IN, OCCURRED_ON, INVOLVES_PERSON, INVOLVES_ORG, INVOLVES_VEHICLE, HAS_DEATH_COUNT, HAS_INJURY_COUNT, HAS_DAMAGE_COUNT, HAS_AFFECTED_COUNT, HAS_CROP, HAS_PRODUCTION_AMOUNT, HAS_CRIME_TYPE, HAS_DISASTER_TYPE, ARRESTED_BY, REPORTED_BY, LOCATED_IN, PART_OF, ALIAS_OF (`prepare_re_dataset.py:44`).
* The `newsintel_staging/kg/` taxonomy (13 entities / 16 relations) belongs to a **superseded** lineage (NER span-F1 0.507, RE macro-F1 0.452 per `evaluation-status.md` §7) and must not be mixed into the paper's ontology.

## Reconciliation of label mappings across checkpoint, history and config — status

| Item | Config / code | Historical report | Checkpoint `config.json` `id2label` |
|---|---|---|---|
| relevance ids | 0 = not_relevant, 1 = relevant | same | **MISSING** (bundle not available) |
| event_type order | accident, disaster, crime | same (thresholds keyed by name) | MISSING |
| NER ids | list order, `O`=0 | doc says 23 tags | MISSING; **must be diffed** against `ENTITY_TYPES` order before any per-label claim |
| RE ids | list order, `NO_RELATION`=0 | doc: 19 classes (only 12 documented) | MISSING |
| evidence input | registry: text-pair | commit a34edb4: trained single-sentence | **conflict, VERIFIED in repo text**; checkpoint behaviour MISSING |

Local-lineage discrepancy that is VERIFIED: `data/distill/xlmr/` NER (13 entities, span-F1 0.507) and RE (16 labels, macro-F1 0.452) are a **different, weaker** family from the published 11/19 models. The three document-level students in `data/distill/xlmr/{relevance,eventtype,evidence}` correspond to lineage B (see `01_REPOSITORY_AUDIT.md` §7).

## Architectural claims the data support — and do not

| Claim | Supported? |
|---|---|
| "Five independent stages with separately tuned operating points" | Yes (code, registry, per-label thresholds). |
| "Target-conditioned evidence selection" | **Plausible for the published model** (pair input) but **no conditioned-vs-unconditioned ablation exists**; the Aug-11 lineage-B checkpoint is single-sentence. The conditioning ablation (`14_BASELINE_ABLATION_REPORT.md`) is therefore REQUIRED before using the phrase; with pair input the commit message reports lower F1 (0.654 vs 0.668). |
| "Recall-first gate" | Design intent VERIFIED (`recall_floor` 0.97, validation-set threshold). Operating point conflict: 0.0982 (published) vs 0.81 (INT8 recalibration for F1). |
| "CPU ONNX INT8 serving, no LLM at run time" | Implemented and smoke-tested in repo; **no latency/throughput/memory measurement exists** (`12_COMPUTATIONAL_PERFORMANCE.csv`). INT8-vs-FP32 accuracy gap: MISSING. |
| "Multilingual XLM-R covers Bengali and English without language ID" | Plausible by design; per-language metrics exist only for evidence (bn-F1 0.588). |

## Update after the Drive intakes
Published bundles = lineage A. Parameter counts remain INFERRED (~278 M), but the INT8 files are **278.3–278.9 MB** each (measured). Published training data sizes: relevance 8,992 train rows; event-type 8,949 (incl. no-event negatives); NER 50,130 sentences; RE 98,978 pairs; evidence 108,721 sentence rows. NER manifest version on Drive `cb9d7a923e269` (2026-07-24) differs from the registry's `c2d3e275106dc`.
