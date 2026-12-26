# Checkpoint revisions, dataset licences and open provenance items (v0.4)

Sources: public Hugging Face model/dataset API and `model_manifest.json` files fetched 2026-12-26 (no private data). Status: RECOMPUTED = read directly from the Hub in this session.

## 1. Published model revisions (Hub `main`)
| Repo | Hub `main` manifest `version` | Hub tag | Hub licence | Drive manifest version | Verdict |
|---|---|---|---|---|---|
| newsintel-relevance | c549c9b441a7c | c549c9b441a7c | cc-by-nc-4.0 | same | consistent |
| newsintel-event-type | cf651b4757647 | cf651b4757647 | cc-by-nc-4.0 | same | consistent |
| newsintel-evidence | c749dd7cf2726 | c749dd7cf2726 | (card not readable: rate limit) | same | consistent; licence not re-checked |
| newsintel-ner | c2d3e275106dc | c2d3e275106dc | cc-by-nc-4.0 | cb9d7a923e269 | **conflict resolved: Hub `main` and registry say c2d3e275106dc; the Drive string is not a Hub revision** |
| newsintel-re | c3350e03a50db | c3350e03a50db | cc-by-nc-4.0 | same | consistent |

NER detail: the NER repo also holds an earlier manifest at revision c2d3e275106dc dated 2026-07-20 07:44 UTC, with an empty metrics block, and a later `main` manifest of 2026-07-20 09:39 UTC that carries the metrics (overall F1 0.8407189690255482). The version string is the same; the metrics were added to the same revision label. Cite the metrics as 'NER main manifest, F1 0.8407'. Which local checkpoint produced `cb9d7a923e269` remains unidentified (MISSING); the manuscript should cite `c2d3e275106dc`.

Base checkpoint: the original training runs loaded `xlm-roberta-base` by name; the Hub commit of the base model at that time is not recorded (PENDING; record it from the next Colab run via `from_pretrained(...)._commit_hash`).

## 2. Dataset licences (from Hub dataset cards; not legal advice)
| Dataset | Hub id | Licence on card | Use in NewsIntel | Note |
|---|---|---|---|---|
| WikiANN | unimelb-nlp/wikiann | `unknown` | NER (bn, en) | licence not declared; underlying Wikipedia text is CC-BY-SA; flag in manuscript |
| MultiCoNER v2 | MultiCoNER/multiconer_v2 | CC-BY-4.0 | downloaded; absent from recovered NER test composition | do not claim use in evaluation |
| Re-DocRED | tonytan48/Re-DocRED | MIT | RE, evidence | |
| DocRED | thunlp/docred | MIT | (parent of Re-DocRED) | |
| SemEval-2010 Task 8 | SemEvalWorkshop/sem_eval_2010_task_8 | none on card | RE | licence unverified |
| FEVER | fever/fever; copenlu/fever_gold_evidence | CC-BY-SA-3.0 and GPL-3.0 | evidence | share-alike: check compatibility with a cc-by-nc release |
| HotpotQA | hotpotqa/hotpot_qa | CC-BY-SA-4.0 | evidence | share-alike |
| Bangladeshi news corpora (Kaggle) | n/a | not verified per source | all in-domain tasks | redistribution rights and date quality unverified; article text must not be published |

Released model weights are cc-by-nc-4.0; whether that is compatible with share-alike training data (FEVER, HotpotQA, WikiANN-derived) needs the owner's legal check before claiming a licence in the manuscript.

## 3. Items that remain unresolved
- ~758,000 'collected articles': only a '758/758' progress string was found; excluded (correct). Origin MISSING.
- 3,954 of 11,240 Pass-1 labels with no logged successful teacher call: origin MISSING. Possible explanations (earlier run, different log, manual recovery) are unverified.
- Incident table `11_incidents_*` is absent from the Drive copy, so incident-sibling overlap with training articles cannot be checked for the Bengali NER subset (DEC-04).
- Per-source news licences: MISSING.
