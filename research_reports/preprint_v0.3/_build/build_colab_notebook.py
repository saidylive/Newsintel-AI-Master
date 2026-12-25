"""Generate the Colab notebook that retrains NER and RE on the leakage-controlled v3 splits (status: PENDING until run)."""
import json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1] / "notebooks"; OUT.mkdir(exist_ok=True)
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
cells = [
 md("""# NewsIntel v0.3 — retrain NER and RE on leakage-controlled splits (Colab, GPU)
**Status: PENDING — this notebook has not been executed; nothing in it is a result.**

Protocol (frozen before training): same architecture and hyper-parameters as the published models (xlm-roberta-base, 2 epochs, batch 16, lr 2e-5, max_length 256, seed 13, fp16 on CUDA);
checkpoint selected on the **validation** split only; the **test** split is evaluated **once** (a `TEST_LOCK` file prevents a second evaluation);
outputs go to a NEW directory (existing checkpoints and reports are never touched). Runtime: use a GPU runtime (L4/A100 ≈ 15–40 min per model — ESTIMATE, record the real value from `run_environment.json`)."""),
 code("""from google.colab import drive; drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/newsintel-ai'            # ORIGINAL data (read-only for this notebook)
V3   = '/content/drive/MyDrive/newsintel-ai-v3'         # NEW root for everything this notebook writes
COMMIT = 'a34edb49dbd99d6f91d325ebfeccdb3842ba87f3'      # base commit; also unzip the v0.3 package's code/ folder on top (new files)
import os; os.makedirs(V3, exist_ok=True)"""),
 code("""!git clone https://github.com/saidylive/Newsintel-AI-Master /content/repo && cd /content/repo && git checkout $COMMIT
# upload NewsIntel_Preprint_Validation_v0.3.zip to /content, then:
!unzip -q -o /content/NewsIntel_Preprint_Validation_v0.3.zip -d /content/pkg && cp -r /content/pkg/NewsIntel_Preprint_Validation_v0.3/code/ml /content/pkg/NewsIntel_Preprint_Validation_v0.3/code/tests /content/repo/
!pip -q install -e /content/repo transformers datasets accelerate scikit-learn pyarrow
import os, sys; os.chdir('/content/repo'); sys.path.insert(0, '/content/repo')
!nvidia-smi; !python -c "import torch,transformers;print(torch.__version__, transformers.__version__)" """),
 md("## 1. Rebuild the v3 splits from the ORIGINAL files + committed manifests (hash-checked)"),
 code("""MAN = '/content/pkg/NewsIntel_Preprint_Validation_v0.3/manifests'
!python -m ml.data_splits materialize --source-root $ROOT --manifest-dir $MAN --private-dir $V3/splits_v3 --datasets ner re
# materialize compares sha256 of every rebuilt file with the manifest and fails on a mismatch"""),
 code("""import shutil, os
P = f'{ROOT}/data/generic/processed'
for t in ('ner', 're'):
    d = f'{V3}/splits_v3_flat/{t}'; os.makedirs(d, exist_ok=True)
    for s in ('train', 'valid', 'test'): shutil.copy(f'{V3}/splits_v3/{t}/{s}.jsonl', f'{d}/{t}_{s}.jsonl')
    for m in ('label2id', 'id2label'): shutil.copy(f'{P}/{t}_{m}.json', f'{d}/{t}_{m}.json')
print(os.listdir(f'{V3}/splits_v3_flat/ner'), os.listdir(f'{V3}/splits_v3_flat/re'))"""),
 md("## 2. Post-materialisation leakage audit (must pass before any training)"),
 code("""!python -m ml.evaluation.audit_leakage_v3 --help | head -20   # run the NER/RE audits on $V3/splits_v3 as documented in research_reports/preprint_v0.3/16_REPRODUCIBILITY_AND_TEST_REPORT.md"""),
 md("## 3. Train NER and RE (frozen config written first; best checkpoint by VALIDATION; one locked TEST evaluation)"),
 code("""import time; stamp = time.strftime('%Y%m%d_%H%M%S')
!python -m ml.training.retrain_v3 --task ner --splits $V3/splits_v3_flat/ner --out $V3/retrain/ner_v3_$stamp --epochs 2 --batch-size 16 --lr 2e-5 --max-length 256 --seed 13"""),
 code("""!python -m ml.training.retrain_v3 --task re  --splits $V3/splits_v3_flat/re  --out $V3/retrain/re_v3_$stamp  --epochs 2 --batch-size 16 --lr 2e-5 --max-length 256 --seed 13"""),
 md("## 4. Breakdowns + grouped-bootstrap CIs (predictions contain labels only; the test file is used only for source/language/group)"),
 code("""!python -m ml.evaluation.analyze_retrain_v3 --task ner --run $V3/retrain/ner_v3_$stamp --test-file $V3/splits_v3_flat/ner/ner_test.jsonl --out $V3/retrain/ner_v3_$stamp/analysis.json
!python -m ml.evaluation.analyze_retrain_v3 --task re  --run $V3/retrain/re_v3_$stamp  --test-file $V3/splits_v3_flat/re/re_test.jsonl  --out $V3/retrain/re_v3_$stamp/analysis.json"""),
 md("## 5. Share ONLY these sanitised files back (no text): `frozen_config.json`, `frozen_config.sha256`, `metrics.json`, `run_environment.json`, `training_log_history.json`, `test_predictions.jsonl` (labels only), `analysis.json`. Do not share model weights or split files."),
 code("""!cd $V3/retrain && for d in ner_v3_$stamp re_v3_$stamp; do mkdir -p share/$d; cp $d/{frozen_config.json,frozen_config.sha256,metrics.json,run_environment.json,training_log_history.json,test_predictions.jsonl,analysis.json} share/$d/; done; ls -R share"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "accelerator": "GPU", "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "retrain_v3_ner_re_colab.ipynb").write_text(json.dumps(nb, indent=1) + "\n"); print("wrote notebook", len(cells), "cells")
