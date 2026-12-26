# Remaining blockers (v0.4)

P0 blocks a core claim; P1 a reviewer will test it; P2 strengthens. Statuses: BLOCKED (cannot proceed without something outside the repo), PENDING (ready to run).

| # | Item | P | Status | Needs | Est. (ESTIMATE) |
|---|---|---|---|---|---|
| 1 | Verify NER/RE Colab results (hashes, hardware, runtime, seed, effective config) | P0 | PENDING | link to `newsintel-ai-v3/retrain/share` | minutes once shared |
| 2 | Joint-split XLM-R retraining: relevance, event type, evidence | P0 | PENDING | Colab GPU, `retrain_v4_joint_colab.ipynb` | ~1-2 GPU h (L4) |
| 3 | Holdouts H1-H3 with XLM-R (relevance, event type) | P1 | PENDING | Colab GPU | ~1.5 GPU h |
| 4 | Seed repeats (3 extra seeds) | P1 | PENDING | Colab GPU | ~3 GPU h |
| 5 | Two-reviewer judgments of 100 evaluator cases, adjudication, `validate_evaluator` | P0 | BLOCKED | two bilingual reviewers + adjudicator | reviewers' time |
| 6 | Gold-300 annotation (45 pilot, 225 test) | P0 | BLOCKED | approvals in `GOLD300_DECISIONS_FOR_APPROVAL.md`, owner's academic guidelines, annotators, ethics sign-off | weeks |
| 7 | Bengali news NER gold subset (300 sentences) | P1 | BLOCKED | two annotators; guidelines review | reviewers' time |
| 8 | NER/RE article ids (upstream linkage) and joint re-split | P1 | BLOCKED | original pipeline re-run to attach ids; research task for later version | days |
| 9 | Re-export ONNX INT8 for retrained models and re-run FP32-vs-INT8 | P2 | PENDING | after step 2 | ~1 h |
| 10 | Full-pipeline CPU throughput; cached vs uncached | P2 | PENDING | quiet machine | ~1 h |
| 11 | Incident table `11_incidents_*` missing from Drive copy | P1 | BLOCKED | file from the original pipeline | n/a |
| 12 | Provenance: ~758,000 articles; 3,954 unlogged Pass-1 labels; base-model Hub commit; news-source licences | P1 | BLOCKED | owner recollection / original logs | n/a |
| 13 | Licence compatibility of cc-by-nc-4.0 weights with share-alike training data (FEVER, HotpotQA, WikiANN-derived) | P1 | BLOCKED | owner's legal check | n/a |
| 14 | Publishing model cards to the Hub | P2 | BLOCKED | owner approval (drafts only in `model_cards/`) | minutes |
| 15 | Paid-LLM baselines | P2 | BLOCKED | explicit approval and a cost estimate; none launched | n/a |
