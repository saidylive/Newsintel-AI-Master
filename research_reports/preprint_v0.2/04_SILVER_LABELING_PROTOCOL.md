# 04 — Silver-label generation protocol (what was actually done)

Status tags as in `01_REPOSITORY_AUDIT.md`. **There is no human gold label anywhere in the repository.** Every label below is one of: *LLM silver*, *rule-derived*, *external annotation* (public datasets), or *random-negative assumption*. The only human artefacts are the author's spot reviews, which are not recorded.

## 1. Label provenance taxonomy

| Class | Where it occurs | Quality statement |
|---|---|---|
| **Human gold** | nowhere (Gold-300 is PLANNED, `13_GOLD_300_READINESS.md`) | — |
| **LLM silver** | Pass-1 `no_event`/`event_type`/evidence sentence; Pass-2 structured fields; hence relevance, event-type, evidence (partly), NER (silver rows), RE (silver rows) | agreement with a 7B–70B open model, unmeasured against humans |
| **Rule-derived** | prefilter keyword/embedding/heuristic UNION; evidence-sentence trigger rule; NER gazetteer "weak-dict" rows; numeric-metric sentences; regex count hints merged into Pass-2 | deterministic, noisy |
| **External annotation** | WikiANN (itself Wikipedia-derived weak labels), MultiCoNER v2 (human, shared-task), Re-DocRED/SemEval-2010 Task 8 (human), FEVER, HotpotQA (human) | domain-shifted (encyclopaedic, mostly English) |
| **Random-negative assumption** | relevance "easy negatives": random corpus articles never sent to the LLM, labelled `0` | contains an unknown share of true events |

## 2. Teacher models — the silver set is a mixture (VERIFIED, important)

Per-call model counts from the executed cost dashboard (`notebooks/staging/99_cost_quality_dashboard.ipynb`, `llm_calls.jsonl` aggregate):

| Provider | Model | Calls | Cost (USD) |
|---|---|---:|---:|
| ollama (local) | `qwen2.5:7b-instruct` | 11,840 | 0 |
| openrouter | `meta-llama/llama-3.3-70b-instruct` | 992 | 0.359567 |
| ollama | `meta-llama/llama-3.1-8b-instruct` | 200 | 0 |
| openrouter | `meta-llama/llama-3.1-8b-instruct` | 100 | 0.004506 |
| groq | `llama-3.3-70b-versatile` | 9 | 0 |
| ollama | `gpt-oss:20b` | 6 | 0 |
| staging | `pass1_fallback_router` | 2 | 0 |
| openrouter | `…llama-3.3-70b-instruct:free` | 1 | 0 |

Additionally the Colab vLLM driver ran **`Qwen/Qwen2.5-14B-Instruct-AWQ`** on an A100-80GB and "resumed after 6,188 already-classified" articles (`notebooks/colab/colab_pass1_pass2_vllm.ipynb`); its call count is MISSING. `13_promotion_payload` attributes the extraction model as `qwen2.5:7b-instruct`.

Consequences for the paper:

* The silver labels are **not from a single teacher**: at least Qwen2.5-7B (Ollama), Qwen2.5-14B-AWQ (vLLM), and Llama-3.3-70B/3.1-8B (OpenRouter). No per-row teacher column exists in the Pass-1/Pass-2 parquets (schema in `pass1_review`), so label heterogeneity cannot be stratified without `llm_calls.jsonl` (MISSING).
* The README/CLAUDE.md narrative ("Groq llama-3.1-8b primary + 70b fallback") describes a **design**, not the executed run: only 9 Groq calls are logged. The $0.36 is OpenRouter 70B (≈$0.3596) + OpenRouter 8B (≈$0.0045) = **$0.3641**; the "26,857 calls" in the README is not reproduced by the 13,150 calls tabulated in the dashboard (the larger number is INFERRED to count log lines incl. cache hits/retries).
* Do not describe the teacher as "Llama-3.1-8B + 70B fallback" in the manuscript.

## 3. Prompts — VERIFIED (code read)

* **Pass-1** (`newsintel_staging/llm/prompts/pass1.py`): zero-shot system prompt defining four target types (accident, disaster, crop_report, crime) with exclusion rules (disease outbreaks are *not* disasters; aggregate crime statistics/opinion are *not* crime). Output constrained by JSON schema (`Pass1Output`); body truncated to **6,000 characters** (`MAX_BODY_CHARS`); returns one **verbatim evidence sentence** per event, `confidence ∈ [0,1]` ("subjective probability").
* **Pass-2** (`prompts/{accident,disaster,crop_report,crime}.py` + `_pass2_common.py`): per-type extraction, same truncation. **Instructs the LLM to translate `location_text` and `event_date_text` to English and to write `summary` in English even for Bengali articles**, while evidence quotes remain in Bengali script. (Consequence: silver location strings are English; predicted NER spans are Bengali surface forms — see `09_END_TO_END_EVALUATION.md`.)
* Pass-2 may be given **regex-extracted candidate counts** ("Pre-extracted candidate counts … use ONLY if the article supports each", `format_hint_block`); LLM values win on conflict (Stage C-β).
* **No few-shot examples** are present in any prompt (VERIFIED by reading all six prompt modules) ⇒ annotation-prompt example overlap with the evaluation data is structurally nil. Temperature 0.0 is the Ollama client default (`ollama_client.py:119`); the temperature/seed actually used with OpenRouter and vLLM are MISSING.
* Exact prompts: the six files above are the full prompt text; the model-side rendered prompts per call are in `llm_calls.jsonl` (MISSING).

## 4. Rule-based filtering and rejection criteria — VERIFIED

| Stage | Rule | Value |
|---|---|---|
| Clean (02) | drop empty / body < 50 words / duplicate `body_hash` | 0 / 27,639 / 386 of 713,239 |
| Prefilter A (02b) | UNION of keyword regex (EN+BN), embedding cosine to type prototypes (15 per type), heuristic floor | cosine 0.60 (en) / 0.72 (bn); min 50 words; MiniLM-L12 multilingual; 800-char blob; **93.3% cut**; kept: keyword-only 44,727, embedding-only 1,029, both 354 |
| Pass-1 fallback router | accept positive if `max(confidence) ≥ 0.7`, else ask the 70B | designed; **effectively inactive**: confidences are saturated (means 0.985–0.995, medians 1.0; only 2 disaster events < 0.7); 2 router calls logged |
| Filter (04) | drop `no_event` | 3,728 / 10,938 dropped (34.08%) |
| Verification (08) | LLM evidence quote must be found in the article (whitespace-normalised, fuzzy-offset map); numeric range sanity | 262 events dropped (no span resolved); span-resolution 97.15%; range warnings: accident.death_count 9, crime.arrested_count 7, crime.suspect_count 4, accident.injury_count 2, disaster.death_count 1 |
| Location (09) | GeoNames BD gazetteer exact + fuzzy (rapidfuzz) | resolved 7,152/8,218 (87.03% of attempted); unresolved 1,066 (foreign 349, low coverage 385, no match 332) |

Note: the verification step checks that a quote **exists**, not that the extracted fields are **correct**. It cannot detect a wrong casualty count with a valid quote. The 97.15% is a string-match rate and must not be presented as an accuracy.

Observed Pass-2 hygiene problem (VERIFIED in a notebook log): `Pass-2 accident returned invalid JSON: Unterminated string` for `bdpratidin__f52ba664ddd86e0a`. Failed/retried call counts per stage are MISSING (`Pass1RunReport` prints `failed=0` for the last 100-article batch only).

Also observed: Pass-2 "accident" inputs include non-Bangladesh and non-incident stories (e.g. "Manila, Beijing agree to 'de-escalate'", "Civil war in Myanmar…", an India/Uttar Pradesh location), i.e. **teacher false positives and out-of-scope events survive Pass-1**; 349 events were unresolvable because the location is foreign.

## 5. Label normalisation

* Text: NFC + whitespace normalisation for span matching (`verify._normalize_ws`); the evaluator uses `unicodedata.normalize('NFC')`, strip, lower only.
* Digits: Bengali→ASCII digit translation exists in `colab_build_classifiers` (`BN2EN`) and `newsintel_staging/pipeline/numbers.py`, but **not** in the end-to-end evaluator (see `09`).
* Event types: `Pass1EventType` ∈ {accident, disaster, crop_report, crime}; the student event-type model keeps only {accident, disaster, crime}.

## 6. How each student's labels are built (weak-supervision methodology)

| Student | Label construction | Known weakness |
|---|---|---|
| Relevance | `relevant = NOT no_event` on Pass-1 snapshot; plus 6,000 (logged output) or 10,000–20,000 (current notebook source / train_t1) **random corpus negatives** | Easy negatives are unlabelled assumptions; **notebook source says `N_RANDOM_NEG = 20_000` but the stored output says 6,000 were added**, so the logged run does not correspond to the saved source |
| Event type | `has_{accident,disaster,crime}` from Pass-1 events on event-bearing articles only | no negatives; crop_report dropped; multi-label is rare (label counts 2,123+1,212+3,218 = 6,553 over 6,532 articles ⇒ ≈21 extra labels, i.e. ≈0.3% of articles; DERIVED) |
| Evidence | positive if the sentence ⊇/⊆ or has token-overlap ≥ 0.6 with an LLM-cited span, **or** it contains a type trigger word *and* an extracted count / location / date; negatives subsampled to ≤ 3× positives | positive rate capped by design (≈25%); the location/date arm matches against **English-translated** `location_text`, so it cannot fire on Bengali sentences ⇒ Bengali positives come only from the span-overlap arm (consistent with the observed bn-F1 0.588, INFERRED) |
| NER | WikiANN (PER/ORG/LOC) + MultiCoNER (if available) + silver rows from Pass-2 + "weak-dict" sentences from articles (capped at 5,000) with gazetteer/suffix rules (`prepare_ner_dataset.py`: "No manual annotation anywhere") | rule/gazetteer labels, Bangla suffix heuristic (`BANGLA_SUFFIX_MAX = 3`); 11 types but `QUANTITY` n=1, `FACILITY` unreported |
| RE | silver relations built from Pass-2 fields + trigger regexes; public Re-DocRED/SemEval pairs; negatives sampled 2:1 from co-occurring entities | NO_RELATION is 57.8% of the 12,373 test pairs; classes `HAS_CROP` n=2, `HAS_PRODUCTION_AMOUNT` n=1 |

## 7. Human verification

None recorded. The "751 recovered Pass-1 labels … ~48 true positives" in CLAUDE.md are LLM labels used to measure **prefilter recall** (`02b` output: "labels available: 1,151 (positives: 179)"); they are not human verification. **Prefilter recall (VERIFIED, executed output of `02b_prefilter`, measured against 1,151 earlier Pass-1 labels): 160 of 179 teacher-positive articles kept ⇒ recall 89.4% (the notebook itself prints "⚠ recall below 95%"); 621 of 972 teacher-negative articles dropped ⇒ specificity 63.9%.** So the "93.3% cut" discards roughly one in ten teacher-positive articles before any model sees them; every downstream count (7,210 / 8,935 / 8,351) is therefore a *lower bound on teacher-detectable events in the corpus*, and the reference set is itself a pre-filtered sample (selection bias: the 1,151 labels were drawn before the final prefilter and are not a random sample).

## 8. What this means for the claims you can make

* "Distillation fidelity to an LLM teacher ensemble" is defensible. "Accuracy on Bangladeshi news" is **not** until Gold-300 exists.
* Report the teacher as a **heterogeneous open-model ensemble** and give the table in §2.
* Report teacher-label saturation (confidence ≈ 1.0) as a limitation of self-reported LLM confidence; do not use it as a calibration claim.

## 9. Update from the call log (second Drive intake; supersedes §2's "per-row teacher MISSING")
* `llm_calls.jsonl` (26,854 parsed lines, 2,369 errors) now gives per-call provider/model/pass/article id. Pass-1 label provenance for the 11,240 final rows: Qwen2.5-7B-Instruct (Ollama) 6,884 articles; **no logged successful call for 3,954 (35.2%)** (older/recovered labels; consistent with the `llm_calls_backup_20260704` and `removed_old_ner_cache_20260704` files on Drive); Qwen2.5-14B-AWQ (vLLM) 203; Llama-3.1-8B (OpenRouter) 98; Qwen2.5-7B-AWQ 97; 29 articles labelled by more than one model.
* Event rates by teacher differ widely (Qwen-7B 58.6%, unlogged 78.6%, Llama-8B 75.5%, Qwen-7B-AWQ 89.7%, Qwen-14B-AWQ 91.1%); by language 78.3% (bn) vs 27.4% (en); the labelled sample contains no `prothomalo` articles.
* Reliability: 8.8% of all logged calls errored; vLLM Qwen-14B 69% of Pass-1 and 39% of Pass-2-accident calls errored (connection), Ollama Qwen-7B 0.2% of Pass-1.
* Confidence: Qwen models report ≥ 0.95 for 97–99% of events (never < 0.7); Llama-3.1-8B reports mean 0.78 with 9.1% < 0.7. The 0.7 fallback router was therefore effectively dead for the Qwen teachers (2 router calls).
* Pass-2 mixture: accident events came from Qwen-7B (2,676 calls), Qwen-14B-AWQ (1,996 calls, 776 errors) and Llama-3.3-70B (306 calls, $0.148); crime from Qwen-7B 825 / Qwen-14B 1,122 / Llama-70B 286; disaster Qwen-7B 1,472 / Llama-70B 369 / Qwen-14B 316.
* The 4,995 + 2,813 `kg_ner_datagen` / `kg_re_datagen` calls (Qwen-7B) generated silver data for the **superseded** KG-lineage NER/RE; the published NER/RE use `newsintel_silver` rows from Pass-2 events plus WikiANN/DocRED and rule dictionaries (`weak_dict`).
