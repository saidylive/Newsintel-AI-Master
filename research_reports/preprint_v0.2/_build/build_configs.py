"""06_TRAINING_CONFIGS.json - configured vs documented vs recoverable training settings."""
import json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1]
V = "VERIFIED"; H = "HISTORICAL_UNVERIFIED"; I = "INFERRED"; M = "MISSING"
HF_DEFAULT = "Hugging Face TrainingArguments default (not set explicitly in repo)"
common_inferred = {
  "optimizer": {"value": "AdamW (torch, fused if available)", "status": I, "basis": HF_DEFAULT},
  "lr_scheduler": {"value": "linear decay after warmup", "status": I, "basis": HF_DEFAULT},
  "weight_decay": {"value": 0.0, "status": I, "basis": HF_DEFAULT},
  "gradient_accumulation_steps": {"value": 1, "status": I, "basis": HF_DEFAULT},
  "max_grad_norm": {"value": 1.0, "status": I, "basis": HF_DEFAULT},
}
cfg = {
 "_meta": {
   "purpose": "Effective training configuration per published model, with provenance of each value.",
   "status_legend": {V: "observed in a primary artifact in this checkout", H: "stated in committed docs, source report not in checkout",
                     I: "derived from code defaults or arithmetic", M: "not recoverable from this checkout"},
   "git_commit_audited": "a34edb49dbd99d6f91d325ebfeccdb3842ba87f3",
   "hf_pinned_revisions": {"relevance": "c549c9b441a7c", "event_type": "cf651b4757647", "evidence": "c749dd7cf2726",
                           "ner": "c2d3e275106dc", "re": "c3350e03a50db"},
   "hf_revision_note": "from model_registry.yaml and notebooks/kg/08_build_kg_from_hf_models.ipynb; these are content-hash tags, not git SHAs. Checkpoint weights are NOT in the checkout, so the revisions could not be dereferenced or hashed.",
   "base_checkpoint": {"name": "xlm-roberta-base", "exact_revision": M, "note": "Training scripts call from_pretrained('xlm-roberta-base') with no revision pin: the exact base commit is not recorded anywhere."},
   "hardware_default": {"value": "NVIDIA L4 24 GB (config comment) / Colab; bf16", "status": I},
   "training_time": {"value": M, "note": "no train_runtime log in checkout"},
 },
 "models": {
  "relevance": {
   "registry_key": "relevance", "hf_repo": "saidylive/newsintel-relevance",
   "task": "binary sequence classification (softmax, 2 classes)", "head": "XLMRobertaForSequenceClassification (dense+tanh+out_proj) over <s> pooled state",
   "label_mapping": {"0": "not_relevant", "1": "relevant", "status": V, "basis": "ml/configs/event_detection.yaml, model_registry.yaml; bundle config.json id2label MISSING"},
   "positive_definition": {"value": "relevant = NOT pass1.no_event", "status": V, "basis": "ml/configs/event_detection.yaml label_col/positive_is_col_false"},
   "configured": {"epochs": 5, "batch_size": 64, "lr": 3e-5, "warmup_ratio": 0.06, "max_length": 256, "precision": "bf16", "seed": 13,
                  "recall_floor": 0.97, "split": "train_test_split 80/10/10 (valid and test each half of the 20% tmp), stratified, random_state=seed",
                  "loss": "class-weighted cross-entropy, w = n_train/(2*bincount) (WeightedTrainer)",
                  "best_checkpoint": "load_best_model_at_end, metric_for_best_model=f1 on validation",
                  "threshold_selection": "highest validation threshold whose validation recall >= 0.97 (train_event_detector.py:254-275)",
                  "status": V, "basis": "ml/training/train_event_detector.py + ml/configs/event_detection.yaml"},
   "documented_historical": {"epochs": 3, "lr": 2e-5, "max_length": 256, "seed": 13, "threshold": 0.0982, "status": H, "basis": "docs/models/evaluation-status.md s1"},
   "discrepancy": "Configured (5 epochs, lr 3e-5) differs from documented (3 epochs, lr 2e-5). Either the published run overrode the config via NEWSINTEL_EVENT_DETECTION_* env vars / in-notebook edits, or the doc is wrong. UNRESOLVED.",
   "epochs_completed": {"value": M}, "train_samples": {"value": M, "note": "generic-lineage dataset not in checkout"},
   "thresholds": {"published": {"threshold": 0.0982, "recall_floor": 0.97}, "status_published": H,
                  "recalibrated_int8": {"threshold": 0.81, "chosen_on": "same held-out 20% later used for reporting", "status": V, "basis": "commit 2a7dcde/a34edb4 messages"},
                  "conflict": "0.0982 (published, recall-first) vs 0.81 (recalibrated F1-optimal). The two thresholds define different operating points; which one the HF bundle ships is MISSING."},
   "onnx_int8": {"export": "ml/inference/export_onnx.py", "graph": "model_int8.onnx", "opset": 14, "exporter": "legacy torch.onnx.export (dynamo=False)", "quantisation": "onnxruntime.quantization.quantize_dynamic, weight_type=QInt8", "status": V, "basis": "ml/inference/export_onnx.py:89-101; applies to all five bundles"},
   **common_inferred},
  "event_type": {
   "registry_key": "event_type", "hf_repo": "saidylive/newsintel-event-type",
   "task": "multi-label sequence classification (sigmoid, 3 heads)", "head": "XLMRobertaForSequenceClassification, problem_type=multi_label_classification",
   "label_mapping": {"0": "accident", "1": "disaster", "2": "crime", "status": V, "basis": "ml/configs/event_classification.yaml; crop_report is NOT a class"},
   "configured": {"epochs": 5, "batch_size": 64, "lr": 3e-5, "warmup_ratio": 0.06, "max_length": 256, "precision": "bf16", "seed": 13,
                  "loss": "BCEWithLogits with pos_weight = min(neg/pos, 10.0)", "pos_weight_cap": 10.0,
                  "split": "80/10/10 train_test_split(random_state=seed), stratified on a label-combination bucket",
                  "best_checkpoint": "metric_for_best_model=macro_f1", "status": V, "basis": "ml/training/train_event_classifier.py, ml/configs/event_classification.yaml"},
   "documented_historical": {"epochs": 3, "pos_weight_cap": 10.0, "thresholds": {"accident": 0.675, "disaster": 0.75, "crime": 0.55}, "status": H, "basis": "docs/models/evaluation-status.md s2"},
   "discrepancy": "Configured 5 epochs vs documented 3 epochs. UNRESOLVED. Training data contains only event-bearing articles (no negatives), so 'is-event' metrics are conditional.",
   "recalibrated_int8_thresholds": {"accident": 0.78, "disaster": 0.51, "crime": 0.74, "status": V, "basis": "commit 2a7dcde"},
   "epochs_completed": {"value": M}, "train_samples": {"value": M}, **common_inferred},
  "evidence": {
   "registry_key": "evidence", "hf_repo": "saidylive/newsintel-evidence",
   "task": "sentence-level binary classification used to rank candidate sentences", "head": "XLMRobertaForSequenceClassification, 2 classes",
   "label_mapping": {"0": "not_evidence", "1": "evidence", "status": V},
   "input_kind": {"registry_declares": "text-pair (target condition, sentence)", "checkpoint_scored_as": "single sentence",
                  "status": V, "basis": "model_registry.yaml vs commit a34edb4 message; eval_bundles.py eval_evidence comment",
                  "implication": "Registry and checkpoint disagree on input format; per the commit message pair-input scores worse. The 'target-conditioned' claim is NOT supported for the scored checkpoint (the colab_build_classifiers lineage passes ev3.sentence only)."},
   "configured": {"epochs": 5, "early_stopping_patience": 2, "batch_size": 256, "grad_accum": 1, "lr": 5e-5, "warmup_ratio": 0.06, "max_length": 192,
                  "precision": "bf16", "seed": 13, "balance_sources": True, "metric_for_best_model": "f1",
                  "public_data_caps": {"max_redocred_docs": 1000, "max_redocred_rels_per_doc": 5, "max_fever": 4000, "max_hotpot": 1500},
                  "status": V, "basis": "ml/training/train_evidence_selector.py, ml/preprocessing/prepare_evidence_dataset.py"},
   "documented_historical": {"epochs": "5 (early stopped)", "batch_size": 256, "lr": 5e-5, "seed": 13, "status": H},
   "colab_build_classifiers_lineage": {"epochs": 2, "max_length": 128, "split": "GroupShuffleSplit(0.2, random_state=0, groups=article_id)", "train": 73821, "test": 18475, "status": V},
   "split": "DOCUMENT-level 80/10/10 shuffle (prepare_evidence_dataset.py), the cleanest of the five; near-duplicate articles across documents not controlled",
   "epochs_completed": {"value": "documented 'early stopped' epoch: MISSING"}, "train_samples": {"value": M}, **common_inferred},
  "ner": {
   "registry_key": "ner", "hf_repo": "saidylive/newsintel-ner", "task": "token classification (BIO)", "head": "XLMRobertaForTokenClassification",
   "label_mapping": {"entity_types": ["PERSON","ORG","LOCATION","DATE","NUMBER","QUANTITY","VEHICLE","CROP","DISASTER_TYPE","CRIME_TYPE","FACILITY"],
                     "labels": "O + B-/I- per type = 23", "status": V, "basis": "ml/preprocessing/prepare_ner_dataset.py:43-47",
                     "note": "Label ids follow list order; the published checkpoint's config.json id2label is MISSING and must be diffed."},
   "configured": {"epochs": 2, "batch_size": 16, "lr": 2e-5, "max_length": 256, "seed": 13, "split": "ROW-level random shuffle (random.seed(13)) of public+silver+weak rows, then 80/10/10 (prepare_ner_dataset.py:416-430); NOT grouped by article or sentence source", "best_checkpoint": "metric_for_best_model=f1 (seqeval)",
                  "status": V, "basis": "ml/training/train_ner.py, ml/configs/named_entity_recognition.yaml"},
   "documented_historical": {"epochs": 2, "status": H},
   "label_sources": "weak: gazetteer/rules over LLM Pass-2 events (capped 5,000 weak rows) + WikiANN (bn,en; PER/ORG/LOC) [+ MultiCoNER v2 if available]",
   "epochs_completed": {"value": M}, "train_samples": {"value": M}, **common_inferred},
  "re": {
   "registry_key": "re", "hf_repo": "saidylive/newsintel-re", "task": "relation classification over [E1]/[E2]-marked sentence", "head": "XLMRobertaForSequenceClassification, 19 classes",
   "label_mapping": {"relations": ["NO_RELATION","OCCURRED_IN","OCCURRED_ON","INVOLVES_PERSON","INVOLVES_ORG","INVOLVES_VEHICLE","HAS_DEATH_COUNT","HAS_INJURY_COUNT","HAS_DAMAGE_COUNT","HAS_AFFECTED_COUNT","HAS_CROP","HAS_PRODUCTION_AMOUNT","HAS_CRIME_TYPE","HAS_DISASTER_TYPE","ARRESTED_BY","REPORTED_BY","LOCATED_IN","PART_OF","ALIAS_OF"],
                     "count": 19, "status": V, "basis": "ml/preprocessing/prepare_re_dataset.py:44-50 (NO_RELATION = id 0)"},
   "configured": {"epochs": 2, "batch_size": 16, "lr": 2e-5, "max_length": 256, "negative_ratio": 2, "seed": 13, "split": "ROW-level random shuffle of (sentence, head, tail) pairs then 80/10/10 (prepare_re_dataset.py:341-345): several pairs from one sentence can land in train and test", "best_checkpoint": "metric_for_best_model=macro_f1",
                  "status": V, "basis": "ml/training/train_relation_extractor.py, ml/configs/relation_extraction.yaml"},
   "documented_historical": {"epochs": 2, "status": H},
   "note": "Negatives are sampled at 2:1 from co-occurring entities in the same sentence; the reported 12,373 test pairs have NO_RELATION 57.8% (7,148), i.e. the test prior differs from the 2:1 training prior only if test was not re-sampled: UNVERIFIED.",
   "epochs_completed": {"value": M}, "train_samples": {"value": M}, **common_inferred},
 },
 "reconciliation_label_ontology": {
   "teacher_ontology (Pass-1)": ["accident","disaster","crop_report","crime"],
   "student_event_type_ontology": ["accident","disaster","crime"],
   "implication": "crop_report (57 stage-04 articles, 61 Pass-2 events, 60 incidents) has no student classifier. Crop must remain a separate extension track.",
   "kg_taxonomy_note": "newsintel_staging/kg/ uses a 13-entity / 16-relation taxonomy (superseded lineage, NER span-F1 0.507, RE macro-F1 0.452 per docs); the published models use 11/19.",
 }
}
(OUT / "06_TRAINING_CONFIGS.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote 06")
