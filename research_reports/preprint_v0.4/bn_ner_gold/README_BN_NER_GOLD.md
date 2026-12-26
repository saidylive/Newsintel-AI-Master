# Independent Bengali news NER subset — PREPARATION package (v0.4)

**Status: PREPARED, UNANNOTATED. No human annotation exists; no NER result on this subset exists.** Provenance of every tag that will ever be in the gold file: `human_gold` only (annotator-set by hand). Public benchmark (WikiANN), silver (LLM), weak-dictionary and rule-derived labels are never mixed into this resource, and `evaluate` refuses any file whose `label_provenance` is not `human_gold`.

## Sampling (seed 20260401; RECOMPUTED on the real corpus; details in `subset_manifest.json`)
* Frame: `02_cleaned_articles.parquet` (sha256 in manifest), language `bn` = 674,575 articles → **655,242 eligible** after exclusions: 18,765 articles whose id is in any teacher/training table (03, 04, 05, 06, 07, 07b + dry-runs, 08, 09, distill task1–4, evidence_{train,valid,test} `document_id`) **or in the Gold-300 pilot/test selection (270 ids)** — 27,982 distinct excluded ids in total; 0 further by id hash-suffix; 2 rows of a duplicated article id; 566 articles outside 40–2,000 words.
* Per source (bdnews24, bdpratidin, prothomalo): draw 4,000 eligible articles uniformly at random (eligible: 384,177 / 89,805 / 181,260), split into sentences (`(?<=[।.!?])\s+`, as in `prepare_ner_dataset.py`), tokenise with the NER tokenizer, keep sentences with **8–60 tokens**, ≥ 6 word tokens and ≥ 80% Bengali-script word tokens.
* Strata: source × weak-dictionary presence (`dict_hit` = any token matches the VEHICLE/CROP/DISASTER_TYPE/CRIME_TYPE dictionaries of `prepare_ner_dataset.py` incl. ≤3-char suffix; `no_dict`) → 6 cells × 50 = **300 sentences**, all cells filled (frame sentences per cell: bdnews24 1,449 / 26,958; bdpratidin 2,128 / 48,067; prothomalo 3,487 / 95,568 for dict_hit / no_dict). The dictionary is used **only** to stratify; no dictionary tag is exported.
* Constraints: one sentence per article; **no 5-word-shingle Jaccard ≥ 0.8** with any of the 62,663 sentences of `ner_train/valid/test` (0 rejections were needed; independent re-check: max Jaccard against the 12,161 Bengali NER sentences = 0) and none among the selected (max pairwise 0.042).
* Inclusion probabilities (approximate; stored in the private key): π ≈ (frame articles / eligible articles) × (n_cell / frame articles with a qualifying sentence in the cell) × (1 / qualifying sentences of that article in the cell); range 1.2e-6 – 2.5e-3. Source quotas are equal (100 per source) although the corpus is not (**[PROPOSED]**), so corpus-level estimates need these weights; per-stratum results do not.
* Sentence-level only: annotators see the sentence, not the article (decision DEC-31).

## Files
| file | location |
|---|---|
| `subset_manifest.json`, `selected_sentence_ids.txt` (salted opaque ids), `ANNOTATION_GUIDELINES_bn_ner.md`, this README | public (`research_reports/preprint_v0.4/bn_ner_gold/`) |
| annotator export `bn_ner_annotator.jsonl` / `.conll` (tokens, **empty** tags, empty `annotator_id`, `label_provenance`, `notes`) | private (`<private>/v04/bn_ner/annotator_export/`) — contains article text |
| `key_PRIVATE.json` (sentence id → article id, source, stratum, group id, inclusion prob.), `release_salt_PRIVATE.txt` | private; never given to annotators |

## Commands
```bash
python -m ml.evaluation.bn_ner_gold build  --root $R --private-dir $PRIV --public-dir research_reports/preprint_v0.4/bn_ner_gold --gold300-selection $GOLD300/selection_PRIVATE.jsonl   # already run
python -m ml.evaluation.bn_ner_gold validate  --annotations a01.jsonl --export $PRIV/annotator_export/bn_ner_annotator.jsonl --report validate_a01.json   # token alignment, BIO, schema, ids, provenance
python -m ml.evaluation.bn_ner_gold agreement --a a01.jsonl --b a02.jsonl --bootstrap 1000 --seed 13 --report agreement.json --disagreement-queue queue.json   # entity F1 + token kappa, BEFORE adjudication
python -m ml.evaluation.bn_ner_gold finalize  --a a01.jsonl --b a02.jsonl --export $PRIV/annotator_export/bn_ner_annotator.jsonl --adjudication adj_a03.jsonl --out gold.jsonl
python -m ml.evaluation.bn_ner_gold evaluate  --gold gold.jsonl --predictions frozen_predictions.jsonl --key $PRIV/key_PRIVATE.json --bootstrap 1000 --seed 13 --report eval.json
python -m pytest tests/test_bn_ner_gold.py -q      # SYNTHETIC fixtures only
```
`evaluate` needs predictions as `{"sentence_id", "tags"}` over the same tokens (23-label schema), computes micro/per-type/per-source entity F1 with a bootstrap over **group ids** (article groups from the key), and prints `REFUSED` (exit 1, no report) if provenance ≠ `human_gold`, fewer than two distinct human annotator ids, missing predictions, or misaligned tokens. Freeze models and thresholds before opening the gold; do not tune on it.

## Limits (do not over-claim)
* Stratified sample of 3 outlets, not a corpus-representative or source-independent holdout; XLM-R pre-training overlap is unknowable.
* Articles in the corpus can duplicate undiscovered articles of the training data (incident siblings are not detected by sentence-level Jaccard); sentence-level overlap with WikiANN was checked only via the NER files, not against Wikipedia.
* 300 sentences give wide per-type intervals (rare types such as CROP, FACILITY will have few spans); report support next to every number.
* The guideline rules marked PROPOSED require owner approval; agreement gates are undefined until then.
* Annotation effort is UNMEASURED (estimate 1–2 minutes per sentence → 5–10 h per annotator).
