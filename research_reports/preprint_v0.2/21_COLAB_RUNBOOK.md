# 21 — What to run in Google Colab (answer to "do I need to run code in Colab?")

> **Update:** after the root-folder intake most of §1–§5 and §8 below were **already executed here** from the Drive files (results in `22_ROOT_FOLDER_INTAKE.md`). Still needing Colab/your machine: (a) FP32/PyTorch latency and INT8-vs-FP32 accuracy for NER/RE/evidence (§7 with `--include-fp32 --compare-pytorch`, GPU optional); (b) the event-type near-duplicate audit and the NER/RE re-split (`audit_leakage` on a rebuilt split; retraining NER/RE needs a GPU, ≈ 15–30 min each on an L4 — ESTIMATE); (c) saving full NER/RE test prediction files (§6 pattern); (d) recording training runtime/GPU/library versions in the next training run; (e) re-running notebook 07 + evaluation to refresh `sample_extracted_events.jsonl` after any fix.

**Short answer.** Not for the paper's existing numbers — those are now verified from the Drive files. Colab (or any machine with the Drive mounted) is needed only for the items below, which require weights, full parquets or a GPU/CPU benchmark that I cannot reach from this container. Everything here is **UNTESTED on real data** (the tools passed synthetic tests only). Run cells in order; paste outputs (JSON/CSV, never article text) or save them to Drive and share the folder.

Prerequisite cell (CPU runtime is enough for 1–6; GPU only for 7):
```python
from google.colab import drive; drive.mount('/content/drive')
ROOT='/content/drive/MyDrive/newsintel-ai'
!git clone https://github.com/saidylive/Newsintel-AI-Master /content/repo && cd /content/repo && git checkout a34edb49dbd99d6f91d325ebfeccdb3842ba87f3
# copy the new tooling from the evidence zip (upload NewsIntel_Preprint_Evidence_v0.2.zip first):
!unzip -q -o NewsIntel_Preprint_Evidence_v0.2.zip -d /content/ev && cp -r /content/ev/NewsIntel_Preprint_Evidence_v0.2/code/* /content/repo/
!pip -q install -e "/content/repo[dev]" scikit-learn scipy pyarrow matplotlib onnx onnxruntime
import os; os.environ['NEWSINTEL_ROOT']=ROOT; os.chdir('/content/repo')
!pip freeze > $ROOT/env_freeze_audit.txt; !nvidia-smi -L; !lscpu | grep "Model name"
```

## 1. Hashes + inventory of everything on Drive (P0, 2 min)
```python
!cd $ROOT && find models data/distill data/generic/processed reports artifacts -type f -not -name '*.safetensors' -not -name '*.bin' -print0 | sort -z | xargs -0 sha256sum > $ROOT/drive_sha256.txt
!cd $ROOT && du -sh models/generic/* data/* 2>/dev/null
```

## 2. Bundle metadata without uploading weights (P0)
```python
import json,glob,os
out={}
for d in glob.glob(f'{ROOT}/models/generic/*'):
    r={}
    for f in ['config.json','model_manifest.json']+[os.path.basename(x) for x in glob.glob(d+'/**/*threshold*.json',recursive=True)]:
        for p in glob.glob(d+'/**/'+f,recursive=True): r[os.path.relpath(p,d)]=json.load(open(p))
    r['files']={os.path.relpath(p,d):os.path.getsize(p) for p in glob.glob(d+'/**/*',recursive=True) if os.path.isfile(p)}
    out[os.path.basename(d)]=r
json.dump(out,open(f'{ROOT}/bundle_metadata.json','w'),indent=1)   # share this file
```
Unlocks: label maps (`id2label`), shipped thresholds (0.098 vs 0.81), INT8 file sizes.

## 3. Leakage audit on the real splits (P0, ≈ minutes, CPU)
```python
!python -m ml.evaluation.audit_leakage --task relevance  --out $ROOT/leak_relevance.json
!python -m ml.evaluation.audit_leakage --task event_type --out $ROOT/leak_event_type.json
!python -m ml.evaluation.audit_leakage --task evidence   --out $ROOT/leak_evidence.json
```
(Also run with `--scheme training_lineage` for the 80/10/10 seed-13 lineage, and for `data/generic/processed/ner_*.jsonl` / `re_*.jsonl` by passing `--data` + `--split-manifest`.)

## 4. Corpus tables: source × language × month, Pass-1 language mix (P1; resolves the "98.5% Bengali" and 758k questions)
```python
import pandas as pd
S=f'{ROOT}/data/staging'
for name in ['01_canonical_articles','02_cleaned_articles','02b_prefilter_results']:
    df=pd.read_parquet(f'{S}/{name}.parquet',columns=['article_id','source','language','published_at'])
    df['month']=pd.to_datetime(df.published_at,errors='coerce').dt.to_period('M').astype(str)
    df.groupby(['source','language']).size().rename('n').reset_index().to_csv(f'{ROOT}/tab_{name}_source_lang.csv',index=False)
    print(name,len(df),df.published_at.min(),df.published_at.max())
p1=pd.read_parquet(f'{S}/03_pass1_results.parquet'); cl=pd.read_parquet(f'{S}/02_cleaned_articles.parquet',columns=['article_id','language','source'])
m=p1.merge(cl,on='article_id'); m.groupby(['language','no_event']).size().to_csv(f'{ROOT}/tab_pass1_lang.csv')
```
Share only the CSVs.

## 5. Teacher-log analysis (P1; needs `llm_calls.jsonl`)
```python
import pandas as pd
L=pd.read_json(f'{ROOT}/data/llm_calls/llm_calls.jsonl',lines=True); print(L.columns.tolist())
cols=[c for c in ['provider','model','pass','status','error'] if c in L.columns]
L.groupby(cols,dropna=False).size().rename('calls').reset_index().to_csv(f'{ROOT}/tab_llm_calls_by_model.csv',index=False)
print(len(L))
```

## 6. Metrics from probabilities per language/source for the three classifiers (P1)
Needs only held-out probabilities. For the published lineage-A relevance/event-type, re-run the *evaluation cells of the training notebooks* (13 and 10 in `notebooks/colab_generic_ie`) with an added line that saves `pd.DataFrame({'id':..., 'lang':..., 'source':..., 'gold':..., 'prob':...}).to_parquet(f'{ROOT}/reports/generic/relevance_test_predictions.parquet')` (and the event-type equivalent). Then:
```python
!python -m ml.evaluation.baselines sweep --data $ROOT/reports/generic/relevance_test_predictions.parquet --score-col prob --label-col gold --out $ROOT/sweep_relevance.json
```

## 7. CPU benchmark of the INT8 bundles (P1; Colab CPU is *not* representative — report the CPU model printed, or run locally)
```python
!python -m ml.evaluation.bench_inference --models-root $ROOT/models/generic --batch-sizes 1 8 32 --seq-lens 64 128 256 --warmup 5 --reps 30 --include-fp32 --out $ROOT/bench_int8_colab.csv
# optional PyTorch comparison (needs torch/transformers): add --compare-pytorch
```

## 8. End-to-end old vs new + ablation (P1; needs `sample_extracted_events.jsonl` + Pass-2 parquets)
```python
!python -m ml.evaluation.e2e_v2 --predictions $ROOT/artifacts/generic/sample_extracted_events.jsonl --silver $ROOT/data/staging --out $ROOT/e2e_v2_real --bootstrap 1000 --seed 13
```
Share `e2e_v2_summary.json` and `diagnostic_ablation.csv` (no text). Its `legacy` block should reproduce 0.772 / 0.132 / 0.032 / 0.016.

## 9. Not Colab, not code
Gold-300 annotation (≈ 60–100 person-hours); decision on which lineage the published bundles belong to (answer from your training notebooks/logs); `xlm-roberta-base` revision (`from transformers import AutoConfig; AutoConfig.from_pretrained('xlm-roberta-base')._commit_hash`).

**Paid APIs:** none of the above calls a paid LLM. Do not re-run Pass-1/Pass-2.
