# 17 — Remaining blockers (v0.3)

P0 = blocks a core claim; P1 = a reviewer will test it; P2 = strengthens. "Owner" = needs your decision or a human.

| # | Blocker | Prio | Owner | Why it matters / what unlocks it | Est. effort (ESTIMATE) |
|---|---|---|---|---|---|
| B1 | **XLM-R NER and RE retraining on v3 splits not executed** (no GPU here) | P0 | you (Colab) | without it no leakage-controlled XLM-R number exists for NER/RE; notebook `notebooks/retrain_v3_ner_re_colab.ipynb` + `ml/training/retrain_v3.py` ready; share back only the sanitised files listed in the notebook | NER ~15–40 min, RE ~20–45 min on L4/A100 |
| B2 | **Human validation of the end-to-end evaluator** (100 blinded cases) | P0 | 2 bilingual reviewers | until judgments exist no protocol (P1–P3) is HUMAN-VALIDATED; all end-to-end numbers are PROVISIONAL; run `validate_evaluator` after | ~6–10 h per reviewer + adjudication (ESTIMATE) |
| B3 | **No human gold benchmark**: Gold-300 selected (45 pilot + 225 test of 300; 30 accepted×non_target slots empty; English 17.8% < 30% target) but **zero annotations** | P0 | you + annotators | any accuracy claim; owner decisions D1–D6 in `15_GOLD300_PILOT_READINESS.md` §8; the user's academic annotation guidelines are not in the repository (reconciliation has 17 open decision points) | 55–92 person-hours (2–3× if full entity/relation annotation) |
| B4 | **Joint article-level split** across relevance, event type and evidence not built (564 v3 evidence-test documents are relevance-train articles) | P1 | you decide | end-to-end evaluation of the cascade stays contaminated; relevance/event/evidence retraining on v3 is optional until then | ~1 h engineering + GPU retraining |
| B5 | **Bengali news NER evaluation** has 16 test sentences in v3 (WikiANN-bn is heavily self-duplicated) | P1 | you / annotators | any Bengali NER claim | new gold subset (≥ 300 news sentences) |
| B6 | **Evidence evaluation limited to news domain** (FEVER ≈ absent from v3 valid/test) | P1 | you | report news-domain only; pooled score uninformative | — |
| B7 | **RE rare relations** (HAS_PRODUCTION_AMOUNT 3/0/0; HAS_CROP, HAS_AFFECTED_COUNT 1 test example; 5 of 19 relations lack test support) | P1 | you | report supported classes only or collect data | data collection |
| B8 | Residual leakage risks: RE/NER have no document ids (head/tail pair overlap 28.7%); NER weak-dictionary provenance NOT_RUN; incident linking heuristic (1,783 + 48 events unlinked); no temporal/source hold-out; teacher not split-aware | P1 | — | no leakage-free claim possible | temporal hold-out split ~1 h |
| B9 | **e2e evaluator defects D1–D14** identified; corrected defaults exist in `e2e_protocols`, but `e2e_v2` headline numbers (0.780/0.320/0.282/0.247) must not be cited: D3 labels a relaxed value as "field_exact_match"; D1/D2 accept ±1 counts and ambiguous district names | P1 | — | cite P2 (primary, provisional) with P1/P3 as sensitivity | done in code; needs B2 |
| B10 | Gazetteer coverage: 12,475 of 15,032 distinct predicted location segments do not resolve in the bundled BD.txt | P1 | — | strict location F1 partly measures coverage; improve Bengali gazetteer | ~1–2 days |
| B11 | Event-detection precision cannot be measured: the e2e evaluation set has no non-event articles; the predictor emits one event per article (event recall capped at 0.729) | P1 | — | needs gold non-event articles (Gold-300 includes `non_target` strata) | with B3 |
| B12 | Unresolved provenance: ≈758,000 articles; 3,954 Pass-1 labels with no logged teacher; NER bundle revision conflict (`cb9d7a923e269` vs `c2d3e275106dc`); `xlm-roberta-base` revision unpinned; training runtimes/GPU for the published models | P2 | you | reproducibility paragraph | — |
| B13 | Relevance/event-type/evidence v3 retraining (optional): decision rule satisfied only marginally (≤ 0.5% near-duplicate test rows; 25 incident-overlap articles) | P2 | you | final paper may prefer a single, fully grouped protocol | ~1 GPU-hour total |
| B14 | FP32/PyTorch latency and INT8-vs-FP32 accuracy for NER/RE/evidence | P2 | you | efficiency table (INT8 relevance/event-type done in v0.2 intake) | ~1 h |
| B15 | Licences: Kaggle sources and auxiliary datasets (WikiANN, MultiCoNER, Re-DocRED, SemEval, FEVER, HotpotQA); showing article text to annotators | P1 | you | any data/model release; Gold-300 ethics/IRB | — |
| B16 | Paid-LLM work: none launched. A zero-shot LLM baseline on Gold-300 would need explicit approval and a cost estimate | P2 | you | teacher comparison | — |

## Human tasks (cannot be done by tooling)
1. Two reviewers judge the 100 evaluator cases (`private/evaluator_review/review_cases.csv`; guidelines `10_*`); adjudicate; run `python -m ml.evaluation.validate_evaluator --judgments … --key …`.
2. Provide academic annotation guidelines and settle Gold-300 decisions; recruit/qualify annotators; ethics sign-off.
3. Run the Colab notebook for NER and RE.
4. Decide on the joint split, the temporal hold-out and the Bengali news NER gold set.
