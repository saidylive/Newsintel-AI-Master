"""Generate the CSV/JSON evidence tables for preprint v0.2.

Every row is transcribed from a primary artifact present in this checkout
(code, configs, git history, executed-notebook cell outputs, committed docs).
Nothing here is recomputed from raw predictions -- the raw predictions, the
parquets and the checkpoints are NOT in this checkout (they live on the
Google-Drive training volume). `status` uses the owner's taxonomy:
VERIFIED | HISTORICAL_UNVERIFIED | INFERRED | MISSING | PLANNED.
VERIFIED here means "observed in a primary artifact in this repo", with the
basis stated in `verification_basis`; no number was reproduced by re-execution.
"""
import csv, json, pathlib

OUT = pathlib.Path(__file__).resolve().parents[1]

def w_csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(header); wr.writerows(rows)

NB = "executed-notebook cell output committed in repo"
DOC = "committed documentation (docs/models/evaluation-status.md); underlying report files not in checkout"

# ---------------------------------------------------------------- 03 dataset statistics
H3 = ["id","dataset","stage","source_artifact","languages","rows","train","val","test",
      "class_distribution","label_provenance","status","verification_basis","notes"]
R3 = [
 ["D01","resultpf (Daily Star etc., early canonical build)","01 ingest (early run)","notebooks/staging/01_ingest_normalize.ipynb","en",13674,"","","",
  "raw publisher nulls 1,572; duplicate article_ids 2,752 (20.1%)","none (unlabelled)","VERIFIED",NB,
  "Earlier single-source run of notebook 01. Superseded by the multi-source merge (01b/01c)."],
 ["D02","Canonical corpus (multi-source Kaggle merge)","01/01b/01c canonical","notebooks/staging/02_clean_dedup.ipynb; 01b output 'Existing canonical articles: 713,239'","bn+en",713239,"","","",
  "en 10,845; bn 702,394","none (unlabelled)","VERIFIED",NB,
  "98.5% Bengali. Sources per 01b: resultpf, bdaily_en, prothomalo, bdpratidin, bdnews24 (+ebiswas Bangla newspaper dump, 22.8 GB, explored in 01d). Per-source counts: MISSING."],
 ["D03","Cleaned corpus","02 clean_dedup","notebooks/staging/02_clean_dedup.ipynb","bn+en",685214,"","","",
  "dropped: empty 0, short(<50 words) 27,639, duplicate body_hash 386","none","VERIFIED",NB,
  "Exact body-hash dedup only; near-duplicate/syndicated copies NOT removed."],
 ["D04","Prefilter survivors (Stage A)","02b prefilter","notebooks/staging/02b_prefilter.ipynb; 02c; colab_build_classifiers","bn+en",46110,"","","",
  "keyword-only 44,727; embedding-only 1,029; both 354; cut 93.3%","rule/embedding heuristics (not labels)","VERIFIED",NB,
  "Rows=46,110 (02b, 03). Unique article_id=46,107 (02c, colab_build_classifiers). The 3-row gap is INFERRED to be duplicate article_ids; not confirmed."],
 ["D05","Pass-1 silver snapshot A (relevance dataset of colab_build_classifiers)","03 pass1 (snapshot)","notebooks/colab/colab_build_classifiers.ipynb","bn+en",10088,"","","",
  "events 6,583; hard no-event 3,505","LLM silver (mixed teachers)","INFERRED","derived: 16,088 relevance rows = 6,583 pos + 9,505 neg; 6,000 of the negatives are random easy negatives => 3,505 hard negatives; 6,583+3,505=10,088",
  "The '6,583' in manuscript v0.1 corresponds to the POSITIVE count of this snapshot, not to a stage-04 retained set."],
 ["D06","Pass-1 silver snapshot B (train_t1_relevance / 02c)","03 pass1 (snapshot)","notebooks/staging/train_t1_relevance.ipynb; 02c","bn+en",10188,"","","",
  "events 6,584; no-event 3,604 (02c bench: 10,204 labelled, 6,584/3,620)","LLM silver (mixed teachers)","VERIFIED",NB,""],
 ["D07","Pass-1 silver snapshot C (final staging run)","03/04 pass1","notebooks/staging/03_pass1_classification.ipynb; 04; 12_evaluation","bn+en",10938,"","","",
  "no_event 3,728 (34.08%); target-event articles 7,210 (accident 2,329 / disaster 1,321 / crop_report 57 / crime 3,530 article-level; 27 multi-type)","LLM silver (mixed teachers)","VERIFIED",NB,
  "Stage-04 retained = 7,210 articles (not 6,583). Pass-1 coverage of the 46,110 survivors = 23.7%."],
 ["D08","Pass-2 extracted events","05-07b pass2","notebooks/staging/08_verification.ipynb; 12_evaluation","bn+en",9197,"","","",
  "accident 3,403 (1,976 articles); disaster 1,386 (1,302); crop_report 61 (50); crime 4,347 (3,440)","LLM silver","VERIFIED",NB,""],
 ["D09","Verified events","08 verification","notebooks/staging/08_verification.ipynb","bn+en",8935,"","","",
  "passed 8,916 + 19 with warnings; dropped 262 (no span resolved); span-resolution 97.15%","LLM silver + automatic span check","VERIFIED",NB,
  "Per-type after verification: crime 4,198; accident 3,315; disaster 1,361; crop_report 61."],
 ["D10","Incidents (clustered)","11 clustering","notebooks/staging/11_clustering.ipynb; 13_promotion_payload","bn+en",8351,"","","",
  "accident 3,095; disaster 1,201; crop_report 60; crime 3,995; multi-member 467; number_history 10,175","derived","VERIFIED",NB,
  "Promotion payload: members 8,935; evidence rows 18,180; entity rows 5,266; 6 distinct publishers."],
 ["D11","Relevance classifier data (colab_build_classifiers lineage)","distill task1","notebooks/colab/colab_build_classifiers.ipynb","bn+en",16088,12870,"",3218,
  "label 0: 9,505; label 1: 6,583 (6,000 of the negatives are random easy negatives from the 703,135-article canonical pool)","LLM silver + random-negative sampling","VERIFIED",NB,
  "80/20 random split; no validation set. Random easy negatives are NOT silver-labelled; they are assumed non-events."],
 ["D12","Relevance classifier data (train_t1_relevance lineage)","distill task1 v2","notebooks/staging/train_t1_relevance.ipynb; HEAD commit a34edb4","bn+en",20188,16150,"",4038,
  "Pass-1 10,188 (6,584 events) + 10,000 random negatives (seed 42)","LLM silver + random-negative sampling","INFERRED","20,188 rows printed by notebook; 4,038 = ceil(0.2*20,188) matches the held-out count quoted in commit a34edb4; 16,150 printed as C-sweep train set",
  "This (not D11) is the dataset whose test size equals the 4,038 rows scored in eval_bundles.py. Which one trained the PUBLISHED relevance bundle is UNRESOLVED."],
 ["D13","Event-type classifier data","distill task2","notebooks/colab/colab_build_classifiers.ipynb","bn+en",6532,5225,"",1307,
  "accident 2,123; disaster 1,212; crime 3,218 (multi-label; crop_report absent)","LLM silver","VERIFIED",NB,
  "Only articles with >=1 of the three types; there are NO negatives, so 'is-event' metrics from this model are conditional on an event being present."],
 ["D14","Evidence sentence data (colab_build_classifiers lineage)","distill task3","notebooks/colab/colab_build_classifiers.ipynb; HEAD commit","bn+en",92296,73821,"",18475,
  "positive rate: MISSING","LLM evidence spans -> weak sentence labels","INFERRED","73,821 + 18,475 printed by notebook; sum computed here",
  "GroupShuffleSplit by article_id (0.2, seed 0)."],
 ["D15","Numeric-relevance data (unpublished)","distill task4","notebooks/colab/colab_build_classifiers.ipynb","bn+en",12388,"","","",
  "{0: 9,291, 1: 3,097}","rule-derived","VERIFIED",NB,"Not one of the five published models."],
 ["D16","Generic-lineage relevance/event-type/evidence training sets (ml/training; Colab generic_ie notebooks 10-13)","generic lineage","ml/training/train_*.py; ml/configs/*.yaml","bn+en","MISSING","","","","MISSING","LLM silver + public data","MISSING","none: generated reports were on the training Drive",
  "Row counts, class balance and split sizes of the data that trained the PUBLISHED v. c549c9b441a7c / cf651b4757647 / c749dd7cf2726 are not recoverable from this checkout."],
 ["D17","Evidence-selector domain slice (newsintel)","generic lineage eval","docs/models/evaluation-status.md","bn+en",7555,"","","7555","blended with FEVER/HotpotQA/Re-DocRED","LLM silver + public","HISTORICAL_UNVERIFIED",DOC,"n=7,555 is the size of the in-domain evaluation slice quoted in the doc."],
 ["D18","NER test set (11 types, BIO)","generic lineage eval","docs/models/evaluation-status.md","bn+en","MISSING","","","MISSING",
  "entity support: LOCATION 2,759; ORG 2,302; PERSON 2,284; VEHICLE 527; CRIME_TYPE 298; DISASTER_TYPE 249; NUMBER 131; DATE 105; CROP 32; QUANTITY 1 (sum 8,688); FACILITY not listed","weak/rule+gazetteer+WikiANN labels (silver)","HISTORICAL_UNVERIFIED",DOC,
  "Includes WikiANN (itself weakly annotated). Per-source and per-language support: MISSING."],
 ["D19","RE test set (19 relations)","generic lineage eval","docs/models/evaluation-status.md","bn+en",12373,"","",12373,
  "NO_RELATION 7,148 (57.8%); LOCATED_IN 3,419; PART_OF 558; OCCURRED_ON 457; OCCURRED_IN 246; INVOLVES_VEHICLE 197; HAS_CRIME_TYPE 134; INVOLVES_ORG 85; HAS_DEATH_COUNT 35; HAS_DISASTER_TYPE 24; HAS_CROP 2; HAS_PRODUCTION_AMOUNT 1","rule/silver + Re-DocRED/SemEval","HISTORICAL_UNVERIFIED",DOC,"Test pairs are 12,373 (doc). Train/val sizes MISSING."],
 ["D20","End-to-end alignment set","e2e eval","docs/models/evaluation-status.md","bn+en",7012,"","","","MISSING","reference = LLM silver (Pass-2)","HISTORICAL_UNVERIFIED",DOC,"7,012 aligned (prediction, merged-silver) pairs; evaluator code is in repo, inputs are not."],
 ["D21","Historical '~758,000 collected articles'","collection","none","","~758,000","","","","","","MISSING","string not found anywhere in repo, notebooks, docs or git history",
  "Cannot be reconciled from this checkout. Do not cite. Hypothesis (unverified): a pre-merge or pre-dedup raw count across all Kaggle sources."],
 ["D22","Historical '38,120 article records downstream'","unknown","none","","38120","","","","","","MISSING","string not found anywhere in repo, notebooks, docs or git history",
  "Cannot be reconciled. No stage in the recovered funnel has 38,120 rows. Candidates are runs on a different date/version; do not cite."],
 ["D23","Auxiliary: WikiANN (bn, en)","NER training","ml/preprocessing/download_public_datasets.py","bn+en","MISSING","","","","PER/ORG/LOC","weak (Wikipedia-derived silver)","MISSING","code only; 01_dataset_download_report.csv not in checkout","Used for NER; rows downloaded vs used not recoverable. License: check dataset card (unimelb-nlp/wikiann)."],
 ["D24","Auxiliary: MultiCoNER v2 (bn, en)","NER training (optional)","ml/preprocessing/download_public_datasets.py","bn+en","MISSING","","","","fine-grained NER","human (shared-task)","MISSING","code only; code says download may be skipped with manual step","Whether it was used in the published NER: unknown."],
 ["D25","Auxiliary: Re-DocRED","RE + evidence","ml/preprocessing/prepare_re_dataset.py; prepare_evidence_dataset.py","en","<=1,000 docs, <=5 rels/doc (evidence cap)","","","","","human (re-annotated DocRED)","INFERRED","caps read from CFG in prepare_evidence_dataset.py","Cap values are configured; the realised row counts are MISSING."],
 ["D26","Auxiliary: SemEval-2010 Task 8","RE fallback","ml/preprocessing/download_public_datasets.py","en","MISSING","","","","","human","MISSING","code only","Used only as fallback if DocRED unavailable (code comment); actual use: unknown."],
 ["D27","Auxiliary: FEVER (copenlu/fever_gold_evidence or fever v1.0)","evidence training","ml/preprocessing/prepare_evidence_dataset.py","en","<=4,000 claims (cap)","","","","","human + Wikipedia","INFERRED","cap read from CFG","Realised rows MISSING. Evaluation-status.md reports FEVER/HotpotQA R@1 0.96-0.98."],
 ["D28","Auxiliary: HotpotQA","evidence training","ml/preprocessing/prepare_evidence_dataset.py","en","<=1,500 questions (cap)","","","","","human","INFERRED","cap read from CFG","Realised rows MISSING."],
]
w_csv("03_DATASET_STATISTICS.csv", H3, R3)

# ---------------------------------------------------------------- 07 experimental results
H7 = ["id","model","lineage","metric","value","eval_set","n_eval","threshold","artifact_graph","label_provenance",
      "status","verification_basis","source","recomputed_from_raw_predictions","caveat"]
def r7(i,m,lin,met,val,es,n,thr,g,prov,st,vb,src,cav):
    return [i,m,lin,met,val,es,n,thr,g,prov,st,vb,src,"no",cav]
R7 = [
 # manuscript v0.1 values (not found in repo at 4 d.p.)
 r7("M01","relevance","A: generic/published (HF c549c9b441a7c)","F1",0.9166,"held-out test (silver)","MISSING","0.0982","FP32 torch (unconfirmed)","LLM silver","HISTORICAL_UNVERIFIED","4-d.p. value absent from repo; repo documents 0.917","manuscript v0.1 / evaluation-status.md (0.917)","Rounds to the repo's 0.917. Report file relevance_metrics.json not in checkout."),
 r7("M02","event_type","A","macro-F1",0.8841,"held-out test (silver)","MISSING","accident 0.675 / disaster 0.75 / crime 0.55","FP32 torch (unconfirmed)","LLM silver","HISTORICAL_UNVERIFIED","4-d.p. value absent; repo documents 0.884","manuscript v0.1 / evaluation-status.md","Event-type data has no negatives (D13)."),
 r7("M03","evidence","A","pooled F1 (blended)",0.6865,"blended: newsintel + FEVER + HotpotQA + Re-DocRED","MISSING","0.5","FP32 torch (unconfirmed)","mixed","HISTORICAL_UNVERIFIED","repo documents 0.687","evaluation-status.md","Blending with easy public data; use the domain slice."),
 r7("M04","evidence","A","in-domain F1",0.5961,"newsintel slice","7555","0.5","FP32 torch (unconfirmed)","LLM silver","HISTORICAL_UNVERIFIED","repo documents 0.596","evaluation-status.md",""),
 r7("M05","ner","A","entity-F1 (exact span+type)",0.8407,"test split (silver/weak)","MISSING","argmax","FP32 torch","weak/silver","HISTORICAL_UNVERIFIED","repo documents 0.841","evaluation-status.md; ner_test_metrics.json (not in checkout)","2 epochs."),
 r7("M06","re","A","macro-F1 (19 classes incl. NO_RELATION)",0.7820,"test pairs","12373","argmax","FP32 torch","silver + public","HISTORICAL_UNVERIFIED","repo documents 0.782","evaluation-status.md; re_test_metrics.json (not in checkout)","Includes the easy NO_RELATION class (F1 0.951); 2 epochs."),
 # other documented values
 r7("H01","relevance","A","precision/recall @0.0982","0.875 / 0.963","held-out test (silver)","MISSING","0.0982","FP32","LLM silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md","Threshold chosen on the validation split (recall floor 0.97) in train_event_detector.py:254-275; test split is separate (80/10/10, seed 13): methodologically clean IF that code produced the published bundle."),
 r7("H02","relevance","A","ROC-AUC / PR-AUC","0.957 / 0.978","held-out test (silver)","MISSING","-","FP32","LLM silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md",""),
 r7("H03","event_type","A","micro-F1 / is-event F1","0.897 / 0.930","held-out test (silver)","MISSING","per-label","FP32","LLM silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md",""),
 r7("H04","evidence","A","recall@1 domain / blended","0.811 / 0.892","newsintel slice / blended","7555 / MISSING","-","FP32","LLM silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md","Public benchmark rows score 0.96-0.98 R@1; the blend is flattering."),
 r7("H05","evidence","A","bn-only F1 (domain)",0.588,"newsintel slice, bn","MISSING","0.5","FP32","LLM silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md","Only per-language breakdown that exists."),
 r7("H06","ner","A","P / R / token-acc","0.826 / 0.856 / 0.944","test split","MISSING","argmax","FP32","weak/silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md",""),
 r7("H07","re","A","accuracy",0.939,"test pairs","12373","argmax","FP32","silver+public","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md","Majority class share is 57.8%."),
 # INT8 rescoring (git history) -- recorded values from commit messages only
 r7("R01","relevance","B/INT8 rescoring (commit a34edb4)","F1",0.9074,"reconstructed split: train_test_split(0.2, rs=0, stratified) over data/distill/task1_relevance_dataset.parquet","4038","0.81 (calibrated on the SAME rows)","INT8 ONNX","LLM silver + random negatives","VERIFIED","value recorded verbatim in commit message; reports/generic/*.json not in checkout","git show a34edb4","THRESHOLD CALIBRATED AND REPORTED ON THE SAME HELD-OUT ROWS (commit 2a7dcde -> a34edb4): optimistic. Whether these rows were unseen by the PUBLISHED bundle is UNVERIFIED (see 11_LEAKAGE_AUDIT.json)."),
 r7("R02","relevance","B/INT8 rescoring","F1 @0.5 (baseline)",0.9057,"same","4038","0.5","INT8 ONNX","same","VERIFIED","commit 2a7dcde message ('0.9057 at 0.5'); calibration F1 0.9107 vs reporting F1 0.9074 differ in the commits - unexplained","git show 2a7dcde","Two different F1 values for the same threshold 0.81 (0.9107 in 2a7dcde, 0.9074 in a34edb4): unreconciled (possible row-count/split difference or rounding)."),
 r7("R03","event_type","B/INT8 rescoring","micro-F1 / macro-F1","0.9646 / 0.9587","train_test_split(0.2, rs=0, unstratified), task2_eventtype_dataset.parquet","1307","accident 0.78 / disaster 0.51 / crime 0.74 (calibrated on the SAME rows)","INT8 ONNX","LLM silver","VERIFIED","commit message a34edb4","git show a34edb4","Same calibrate-on-report problem. The 0.9587 vs README 0.884 gap is NOT explained by the repo: different data/checkpoint lineage or different split."),
 r7("R04","evidence","B/INT8 rescoring","F1 (positive class) @0.5",0.6868,"GroupShuffleSplit(0.2, rs=0, groups=article_id), task3_evidence_dataset.parquet","18475","0.5","INT8 ONNX","LLM evidence spans","VERIFIED","commit message a34edb4","git show a34edb4","Scored as single sentences (text), not (target, sentence) pairs as the registry declares: F1 0.654 as pair vs 0.668 as text per commit message (the headline 0.6868 differs from 0.668: unreconciled, possibly different thresholding/slice)."),
 r7("N01","relevance","B (colab_build_classifiers, FP32 torch)","macro-F1",0.909,"random 20% (3,218 rows)","3218","argmax","FP32 torch","LLM silver","VERIFIED","executed-notebook output","notebooks/colab/colab_build_classifiers.ipynb","Linear head on MiniLM embeddings: 0.799. Epochs/lr are the notebook's (lr 2e-5, bs 16)."),
 r7("N02","event_type","B","micro-F1 (XLM-R / linear)","0.962 / 0.862","random 20% (1,307 rows)","1307","argmax/0.5","FP32 torch","LLM silver","VERIFIED","executed-notebook output","same notebook",""),
 r7("N03","evidence","B","macro-F1 (XLM-R / linear)","0.793 / 0.729","GroupShuffle 20% (18,475 rows)","18475","argmax","FP32 torch","LLM evidence spans","VERIFIED","executed-notebook output","same notebook","max_length 128, 2 epochs."),
 r7("N04","relevance (TF-IDF baseline)","legacy_sklearn","macro-F1 / ROC-AUC","0.888 / 0.961","1,529 samples","1529","-","sklearn","LLM silver","HISTORICAL_UNVERIFIED","committed doc","evaluation-status.md section 7","Different split and sample; context only."),
 # e2e
 r7("E01","end-to-end","A pipeline","event-type accuracy",0.772,"7,012 aligned (pred, merged-silver) pairs","7012","-","mixed","LLM silver (reference)","HISTORICAL_UNVERIFIED","committed doc; evaluator code read (ml/evaluation/evaluate_all.py)","evaluation-status.md s6","See 09_END_TO_END_EVALUATION.md: reference is a per-article merge with majority vote; crop_report cannot be predicted by the 3-label classifier."),
 r7("E02","end-to-end","A pipeline","JSON field exact-match",0.132,"same","7012","-","mixed","LLM silver (reference)","HISTORICAL_UNVERIFIED","committed doc","same","Normalisation is NFC+lower only; Bengali digits, units and language of location strings unnormalised."),
 r7("E03","end-to-end","A pipeline","relation F1 (mean of per-pair F1)",0.032,"same","7012","-","mixed","LLM silver (reference)","HISTORICAL_UNVERIFIED","committed doc","same","Gold relations are synthesised from silver fields; numeric/count tails and person/org counts have no comparable predicted tail."),
 r7("E04","end-to-end","A pipeline","location entity F1 (exact)",0.016,"same","7012","-","mixed","LLM silver (reference)","HISTORICAL_UNVERIFIED","committed doc","same","Gold = union of location_text/district/place keys; predicted spans are surface forms; script/language mismatch is the leading hypothesis (INFERRED, untested without data)."),
 # funnel metrics from 12_evaluation_metrics.json
 r7("P01","pipeline","staging","span-resolution rate",0.9715,"9,197 Pass-2 events","9197","-","-","automatic check vs LLM spans","VERIFIED","executed-notebook output","notebooks/staging/08_verification.ipynb; 12_evaluation","A string-match check that the LLM's quoted evidence exists in the article; not an accuracy measure."),
 r7("P02","pipeline","staging","location resolution (of attempted)",0.8703,"8,218 events with location text","8218","-","-","GeoNames BD lookup","VERIFIED","executed-notebook output","12_evaluation_metrics.json via nb 12","exact 6,495 + fuzzy 657; unresolved 1,066 (foreign 349, low coverage 385, no match 332)."),
 r7("P03","pipeline","staging","numbers located in body",0.020,"MISSING","MISSING","-","-","regex","HISTORICAL_UNVERIFIED","committed README ('2.0%')","README.md","Underlying 10_number_report not inspected; denominator MISSING."),
]
w_csv("07_EXPERIMENTAL_RESULTS.csv", H7, R7)

# ---------------------------------------------------------------- 08 per-class metrics
H8 = ["model","lineage","class","metric","value","support","status","source","note"]
R8 = []
ner = {"DISASTER_TYPE":(0.970,249),"CROP":(0.935,32),"VEHICLE":(0.930,527),"CRIME_TYPE":(0.923,298),"PERSON":(0.907,2284),
       "LOCATION":(0.821,2759),"ORG":(0.773,2302),"NUMBER":(0.743,131),"DATE":(0.555,105),"QUANTITY":(0.000,1)}
for k,(f,s) in ner.items():
    R8.append(["ner","A",k,"F1 (exact span)",f,s,"HISTORICAL_UNVERIFIED","docs/models/evaluation-status.md s4","FACILITY (11th type) not reported" if k=="DISASTER_TYPE" else ("support 1: noise" if k=="QUANTITY" else "")])
rel = {"INVOLVES_VEHICLE":(0.997,197),"HAS_CRIME_TYPE":(0.996,134),"OCCURRED_IN":(0.992,246),"HAS_DISASTER_TYPE":(0.980,24),
       "OCCURRED_ON":(0.958,457),"NO_RELATION":(0.951,7148),"LOCATED_IN":(0.938,3419),"HAS_DEATH_COUNT":(0.932,35),
       "PART_OF":(0.794,558),"INVOLVES_ORG":(0.619,85),"HAS_CROP":(0.000,2),"HAS_PRODUCTION_AMOUNT":(0.000,1)}
for k,(f,s) in rel.items():
    R8.append(["re","A",k,"F1",f,s,"HISTORICAL_UNVERIFIED","docs/models/evaluation-status.md s5","only 12 of 19 relation classes are documented" if k=="INVOLVES_VEHICLE" else ""])
for k,(p,r,f,s) in {"accident":(0.779,0.879,0.826,414),"disaster":(0.677,0.924,0.781,236),"crime":(0.941,0.902,0.921,660)}.items():
    R8.append(["event_type (linear head on embeddings)","B",k,"P/R/F1",f"{p}/{r}/{f}",s,"VERIFIED","colab_build_classifiers executed output","Not the published XLM-R model; baseline."])
R8.append(["event_type","A","accident","tuned threshold",0.675,"MISSING","HISTORICAL_UNVERIFIED","model_registry.yaml published_thresholds","per-class P/R/F1 for the XLM-R model: MISSING"])
R8.append(["event_type","A","disaster","tuned threshold",0.75,"MISSING","HISTORICAL_UNVERIFIED","model_registry.yaml",""])
R8.append(["event_type","A","crime","tuned threshold",0.55,"MISSING","HISTORICAL_UNVERIFIED","model_registry.yaml",""])
for k,(t,f1) in {"accident":(0.78,0.9462),"disaster":(0.51,0.9480),"crime":(0.74,0.9818)}.items():
    R8.append(["event_type (INT8, calibrated)","B/INT8",k,f"F1 @ thr {t}",f1,"MISSING (1,307 rows total)","VERIFIED","commit 2a7dcde message","calibrated on the same held-out rows"])
R8.append(["relevance (linear head)","B","not_relevant","P/R/F1","0.856/0.802/0.828",1901,"VERIFIED","colab_build_classifiers executed output","baseline"])
R8.append(["relevance (linear head)","B","relevant","P/R/F1","0.738/0.805/0.770",1317,"VERIFIED","colab_build_classifiers executed output","baseline"])
R8.append(["pass1 teacher confidence","staging","all four types","mean confidence","crime .9877 / accident .9953 / disaster .9852 / crop .9324",
           "4029/3859/1654/91 events","VERIFIED","12_evaluation_metrics.json via nb 12","LLM self-reported confidence is saturated (median 1.0): uninformative for the fallback router (threshold 0.7)."])
w_csv("08_PER_CLASS_METRICS.csv", H8, R8)

# ---------------------------------------------------------------- 12 compute
H12 = ["item","scope","value","unit","hardware_or_context","status","verification_basis","source","note"]
R12 = [
 ["LLM calls, ollama qwen2.5:7b-instruct","teacher","11840","calls","local Apple-silicon (device 'mps' in nb 02c/train_t1); $0","VERIFIED","executed-notebook output (99 dashboard)","notebooks/staging/99_cost_quality_dashboard.ipynb",""],
 ["LLM calls, openrouter llama-3.3-70b-instruct","teacher","992","calls","OpenRouter API; cost $0.359567","VERIFIED","executed-notebook output","same",""],
 ["LLM calls, openrouter llama-3.1-8b-instruct","teacher","100","calls","cost $0.004506","VERIFIED","same","same",""],
 ["LLM calls, ollama llama-3.1-8b / groq 70b / gpt-oss:20b / router / free 70b","teacher","200 / 9 / 6 / 2 / 1","calls","$0","VERIFIED","same","same",""],
 ["Total teacher cost","teacher","0.364","USD","0.359567+0.004506","VERIFIED","arithmetic on executed output","same","README states $0.36 over 26,857 calls; the dashboard table above sums to 13,150 calls: the 26,857 figure is not reproduced from this checkout (INFERRED: it counts cache/retry log lines)."],
 ["vLLM teacher run","teacher","Qwen/Qwen2.5-14B-Instruct-AWQ","model","Colab NVIDIA A100-SXM4-80GB (81,920 MiB), torch 2.8.0+cu128; concurrency 8; resumed after 6,188 already-classified","VERIFIED","executed-notebook output","notebooks/colab/colab_pass1_pass2_vllm.ipynb","Call count and latency MISSING (llm_calls.jsonl not in checkout)."],
 ["Pass-1 latency (n=7,502)","teacher","mean 10,357 / p50 6,558 / p95 24,855 / max 1,457,519","ms/call","logged call latency; mixed providers","VERIFIED","executed-notebook output","99 dashboard","Max is 24 minutes: includes retries/stalls."],
 ["Pass-2 accident latency (n=2,699)","teacher","mean 14,106 / p50 0 / p95 62,789","ms/call","p50=0 reflects cache hits logged with zero latency","VERIFIED","same","99 dashboard",""],
 ["Pass-2 crime (n=1,048) / disaster (n=1,546) / crop (n=35) latency mean","teacher","16,563 / 9,662 / 12,397","ms/call","","VERIFIED","same","99 dashboard",""],
 ["Pass-1 tokens","teacher","in 10,584,149 / out 1,266,827","tokens","","VERIFIED","same","99 dashboard",""],
 ["Pass-2 tokens (accident/disaster/crime/crop) in","teacher","2,120,925 / 1,125,917 / 1,107,733 / 39,224","tokens","","VERIFIED","same","99 dashboard",""],
 ["Embedding prefilter cost","pipeline","~60-90 s per 30k articles; ~30 min for 700k","time","paraphrase-multilingual-MiniLM-L12-v2 (384-d); cache keyed on (model, ids, char limit)","HISTORICAL_UNVERIFIED","notebook comment in 02b (not a measurement)","notebooks/staging/02b_prefilter.ipynb","Author's estimate in a code comment; not a logged run."],
 ["NewsIntel KG build speed","serving","~0.12 s per article","s/article","not stated","HISTORICAL_UNVERIFIED","notebook config comment","notebooks/kg/08_build_kg_from_hf_models.ipynb","Comment in CONFIG ('~0.12 s each'); hardware and models (ONNX vs torch) unstated."],
 ["Training hardware (generic_ie lineage)","training","Colab L4 24 GB assumed (batch 64 'L4 24GB at seq 256 in bf16')","","config comments","INFERRED","ml/configs/event_detection.yaml comment","ml/configs/*.yaml","No training_time log in checkout."],
 ["mT5-small extraction fine-tune","experiment","300.2M params","params","Colab NVIDIA L4","VERIFIED","executed-notebook output","notebooks/colab/colab_finetune_extraction.ipynb","Not one of the five published models; metrics not recovered."],
 ["xlm-roberta-base parameter count","model","~278M (backbone 277.5M + head)","params","architecture constant","INFERRED","not measured here (torch unavailable)","published XLM-R config","Measure with `sum(p.numel())` once checkpoints are available."],
 ["ONNX INT8 size / latency / throughput / peak RSS","serving","MISSING","","","MISSING","no bundle and no benchmark log in checkout","-","Benchmark harness provided: ml/evaluation/bench_inference.py (see _agent_notes/audit_tools.md)."],
 ["PyTorch vs ONNX INT8 comparison","serving","MISSING","","","MISSING","","-","docs/models/evaluation-status.md s8: 'No latency/throughput benchmark for the ONNX serving path.'"],
 ["Container used for this audit","audit","4 vCPU Intel Xeon 2.30 GHz, 15 GiB RAM, no GPU, Python 3.13, no torch/transformers","","this session only","VERIFIED","lscpu/free","-","Not a performance measurement of the system; recorded so nobody mistakes it for one."],
]
w_csv("12_COMPUTATIONAL_PERFORMANCE.csv", H12, R12)
print("wrote 03, 07, 08, 12")
