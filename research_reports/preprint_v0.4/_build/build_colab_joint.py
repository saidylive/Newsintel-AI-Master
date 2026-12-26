"""Generate the Colab notebook that retrains relevance / event_type / evidence on the corrected JOINT article split (status: PENDING).

    python research_reports/preprint_v0.4/_build/build_colab_joint.py [<commit-sha>]

The commit sha pins the exact code revision the notebook checks out; without it the notebook refuses to run (placeholder).
Preflight (git, installs, materialisation, audit) is fail-fast: any failure raises BEFORE any GPU training cell can run.
"""
import json, pathlib, sys

PIN = sys.argv[1] if len(sys.argv) > 1 else "PIN_COMMIT_BEFORE_USE"
OUT = pathlib.Path(__file__).resolve().parents[1] / "notebooks"; OUT.mkdir(exist_ok=True)
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

HOLDOUTS = ["H1_source", "H2_language_source", "H3_temporal"]
GATE = "assert PREFLIGHT_OK, 'preflight did not pass: run sections 0-2 first (no GPU training allowed)'\n"

cells = [
 md(f"""# NewsIntel v0.4 — retrain relevance, event-type and evidence on the corrected JOINT article split (Colab, GPU)
**Status: PENDING — this notebook has not been executed; nothing in it is a result.**

Code revision pinned by this notebook: `{PIN}` (the notebook verifies `git rev-parse HEAD` equals it).

Protocol (frozen before training, identical for all models): published architecture and hyper-parameters, manifest-matched, not necessarily identical to the original runs
(relevance: xlm-roberta-base binary, 3 ep, batch 16, lr 2e-5, fp16, max_length 256; event_type: multi-label sigmoid, 3 ep, batch 16, lr 2e-5, BCE `pos_weight` capped at 10;
evidence: (target, sentence) pair classifier, 5 ep, early-stopping patience 2, batch 256, lr 5e-5, warmup 0.06, max_length 192, bf16, source-balanced sampling); seed 13.
Checkpoints **and thresholds** are chosen on the **validation** split only; the **test** split is evaluated **once** (`TEST_LOCK`); every run writes into a NEW directory.

**Run order (GPU priority):** 1 relevance, 2 event type, 3 evidence, 4 per-language/source/class analysis, 5 export sanitised results, 6 H1, 7 H2, 8 H3, 9 extra seeds (only if time permits).
Runtime: an L4 (23 GB) is fine. Evidence at batch 256 may run out of memory on 23 GB: if so, STOP and report it (do not silently change the batch size).
Expected GPU time (ESTIMATES; real values come from `run_environment.json`): relevance 10-25 min, event_type 10-25 min, evidence 30-90 min."""),
 md("## 0. Setup and fail-fast preflight (nothing below this section trains until PREFLIGHT_OK is True)"),
 code("""from google.colab import drive; drive.mount('/content/drive')
import os, subprocess, sys, json
ROOT = '/content/drive/MyDrive/newsintel-ai'             # ORIGINAL data (read-only for this notebook)
V3   = '/content/drive/MyDrive/newsintel-ai-v3'          # v0.3 outputs (read-only here; the audit rebuilds the v3 article/evidence splits there)
V4   = '/content/drive/MyDrive/newsintel-ai-v4'          # NEW root for everything this notebook writes
os.makedirs(V4, exist_ok=True)
PREFLIGHT_OK = False

def sh(cmd, cwd=None):
    \"\"\"Run a shell command; print its output; RAISE if it fails (Colab's `!cmd` would silently continue).\"\"\"
    print('$', cmd)
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-6000:])
    if r.returncode != 0:
        raise RuntimeError(f'COMMAND FAILED (exit {r.returncode}): {cmd}')
    return r.stdout

for p in (ROOT,):
    assert os.path.isdir(p), f'missing {p}'
need = [f'{ROOT}/data/generic/processed', f'{ROOT}/data/staging']
assert all(os.path.isdir(p) for p in need), f'original data folders missing under {ROOT}: {need}'"""),
 code(f"""PIN = '{PIN}'
assert not PIN.startswith('PIN_'), 'this notebook was generated without a pinned commit; regenerate it with the commit sha'
if os.path.exists('/content/repo'):
    sh('rm -rf /content/repo')
sh('git clone https://github.com/saidylive/Newsintel-AI-Master /content/repo')
sh(f'git checkout --detach {{PIN}}', cwd='/content/repo')
head = sh('git rev-parse HEAD', cwd='/content/repo').strip()
assert head == PIN, f'checked-out revision {{head}} != pinned {{PIN}}'
assert not sh('git status --porcelain', cwd='/content/repo').strip(), 'working tree is not clean'
sh('pip -q install -e /content/repo transformers datasets accelerate scikit-learn pyarrow')
os.chdir('/content/repo'); sys.path.insert(0, '/content/repo')
import torch, transformers
print('revision', head, '| torch', torch.__version__, '| transformers', transformers.__version__)
assert torch.cuda.is_available(), 'no GPU: switch the runtime to a GPU (an L4 is fine)'
print('GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
sh('nvidia-smi')"""),
 md("""## 1. Materialise the JOINT splits from the ORIGINAL files + committed manifests (sha256-checked; a mismatch raises)
Expected layout afterwards (PRIVATE: contains article text, never share, never commit):
```
$V4/splits_joint/relevance/{train,valid,test}.jsonl      rows {article_id,text,relevant,has_accident,has_disaster,has_crime,has_crop_report,combo,language,source}
$V4/splits_joint/event_type/{train,valid,test}.jsonl     same schema (crop-only articles excluded)
$V4/splits_joint/evidence/{train,valid,test}.jsonl       rows {document_id,target_type,target,target_description,event_type,sentence,sentence_index,label,language,source}
$V4/splits_joint/holdouts/{H1_source,H2_language_source,H3_temporal}/{relevance,event_type}/{train,valid,test}.jsonl
```"""),
 code("""MAN = '/content/repo/research_reports/preprint_v0.4/manifests'
J = f'{V4}/splits_joint'
out = sh(f'python -m ml.data_splits.joint_cli materialize --source-root {ROOT} --manifest-dir {MAN} --private-dir {J} --what all')
assert 'MISMATCH' not in out.upper(), 'sha256 mismatch while materialising: the original files differ from the audited ones'
need = [f'{J}/{t}/{s}.jsonl' for t in ('relevance', 'event_type', 'evidence') for s in ('train', 'valid', 'test')]
need += [f'{J}/holdouts/{h}/{t}/{s}.jsonl' for h in ('H1_source', 'H2_language_source', 'H3_temporal') for t in ('relevance', 'event_type') for s in ('train', 'valid', 'test')]
missing = [p for p in need if not os.path.exists(p) or os.path.getsize(p) == 0]
assert not missing, f'joint split files missing or empty: {missing}'
print('joint layout OK:', len(need), 'files')"""),
 md("## 2. Post-materialisation audit: id checks, then the audit CLI; the notebook ASSERTS zero measured cross-task contamination"),
 code("""def ids(path, col):
    return {json.loads(l)[col] for l in open(path, encoding='utf-8') if l.strip()}
bad = {}
for t, col in (('relevance', 'article_id'), ('event_type', 'article_id'), ('evidence', 'document_id')):
    s = {k: ids(f'{J}/{t}/{k}.jsonl', col) for k in ('train', 'valid', 'test')}
    for a, b in (('train', 'valid'), ('train', 'test'), ('valid', 'test')):
        n = len(s[a] & s[b]); print(f'{t:<10} {a} & {b}: {n} shared {col}s')
        if n: bad[(t, a, b)] = n
r = {k: ids(f'{J}/relevance/{k}.jsonl', 'article_id') for k in ('train', 'valid', 'test')}
e = {k: ids(f'{J}/event_type/{k}.jsonl', 'article_id') for k in ('train', 'valid', 'test')}
for a in r:
    for b in e:
        if a != b and r[a] & e[b]: bad[('relevance-vs-event_type', a, b)] = len(r[a] & e[b])
assert not bad, f'JOINT SPLIT VIOLATION: {bad}'
print('id-level checks passed (NOT a leakage-free guarantee: see residual risks in JOINT_SPLIT_INTEGRITY.md)')"""),
 code("""# the audit compares against the v0.3 article/evidence splits: rebuild those first (hash-verified; writes only under V3/splits_v3)
sh(f'python -m ml.data_splits materialize --source-root {ROOT} --manifest-dir /content/repo/research_reports/preprint_v0.3/manifests --private-dir {V3}/splits_v3 --datasets articles evidence')
sh(f'python -m ml.data_splits.joint_cli audit --source-root {ROOT} --private-dir {J} --v3-dir {V3}/splits_v3 --manifest-dir {MAN} --out-dir {V4}/audit_joint')
audit = json.load(open(f'{V4}/audit_joint/joint_split_audit.json'))
ct = audit['versions']['joint']['cross_task']
print('cross-task (joint):', ct)
assert ct['contaminated_articles'] == 0 and ct['articles_in_more_than_one_partition_within_one_task'] == 0, f'CROSS-TASK CONTAMINATION: {ct}'
assert audit.get('leakage_free_claim') in (False, None), 'audit unexpectedly claims leakage-free'
PREFLIGHT_OK = True
print('PREFLIGHT_OK = True: measured cross-task contamination is 0 (this does not mean leakage-free).')"""),
 md("""## 3. Train (GPU priority 1-3): relevance, then event type, then evidence
Frozen config written first; best checkpoint AND thresholds from VALIDATION; one locked TEST evaluation. A failed command raises; fix the cause before re-running with a NEW stamp."""),
 code("""import time, glob, shutil
stamp = time.strftime('%Y%m%d_%H%M%S'); os.makedirs(f'{V4}/retrain', exist_ok=True); print('stamp', stamp)
def train(task, splits, name, version='joint_v4', extra=''):
    assert PREFLIGHT_OK, 'preflight did not pass: run sections 0-2 first (no GPU training allowed)'
    return sh(f'python -m ml.training.retrain_v3_articles --task {task} --splits {splits} --out {V4}/retrain/{name}_{stamp} --split-version {version} {extra}')"""),
 code("""# 1) relevance on the joint split
train('relevance', f'{J}/relevance', 'relevance_joint')"""),
 code("""# 2) event type on the joint split
train('event_type', f'{J}/event_type', 'event_type_joint')"""),
 code("""# 3) evidence on the joint split (batch 256 is the published setting; if CUDA runs out of memory STOP and report it)
train('evidence', f'{J}/evidence', 'evidence_joint')"""),
 md("## 4. Per-language / per-source / per-class tables with grouped-bootstrap 95% CIs (1,000 draws, seed 13). Predictions hold labels + probabilities only; the private test file supplies metadata."),
 code("""def analyse(task, name, test_dir):
    run = f'{V4}/retrain/{name}_{stamp}'
    return sh(f'python -m ml.evaluation.analyze_retrain_articles --task {task} --run {run} --test-file {test_dir}/test.jsonl --out {run}/analysis.json --csv {run}/analysis_tables.csv')
analyse('relevance', 'relevance_joint', f'{J}/relevance')
analyse('event_type', 'event_type_joint', f'{J}/event_type')
analyse('evidence', 'evidence_joint', f'{J}/evidence')"""),
 md("## 5. Export ONLY sanitised files (no article text, no weights, no split files). Re-run this cell after each later section; it picks up every `*_<stamp>` run."),
 code("""SAFE = ['frozen_config.json', 'frozen_config.sha256', 'thresholds.json', 'metrics.json', 'run_environment.json', 'model_manifest.json', 'training_log_history.json',
        'validation_predictions.jsonl', 'test_predictions.jsonl', 'analysis.json', 'analysis_tables.csv']
share = f'{V4}/retrain/share'
for run in sorted(glob.glob(f'{V4}/retrain/*_{stamp}')):
    dst = f'{share}/{os.path.basename(run)}'; os.makedirs(dst, exist_ok=True)
    for f in SAFE:
        if os.path.exists(f'{run}/{f}'): shutil.copy(f'{run}/{f}', dst)
for root, _, files in sorted(os.walk(share)):
    for f in sorted(files): print(os.path.join(root, f))
print('\\nShare the folder', share, '(sanitised: labels, probabilities, metrics, configs only)')"""),
 md("""## 6-8. Hold-out experiments (relevance and event_type only; evidence has no hold-out design)
H1 = source hold-out (bdnews24 as test), H2 = language/source hold-out (English sources as test; the 286 unknown-source articles are reported separately, see `h2_known_source_sensitivity.csv`), H3 = temporal hold-out (era, language and source are confounded: report accordingly).
Same frozen protocol, new directories. Report hold-out numbers as a SEPARATE experiment, never mixed with the joint-split results."""),
]
for i, h in enumerate(HOLDOUTS, start=6):
    cells.append(code(f"""# {i}) {h}
H = '{h}'
for task in ('relevance', 'event_type'):
    train(task, f'{{J}}/holdouts/{{H}}/{{task}}', f'holdout_{{H}}_{{task}}', version=f'holdout_{{H}}')
    analyse(task, f'holdout_{{H}}_{{task}}', f'{{J}}/holdouts/{{H}}/{{task}}')"""))
cells.append(md("Re-run the export cell (section 5) now: it also copies the `holdout_*` runs."))
cells.append(md("""## 9. Extra seeds (ONLY if time permits; each takes as long as the original run)
Seed repeats estimate training variance. The script's default seed is 13; pass `--seed` through `extra`. Use a new output name per seed."""))
cells.append(code("""# optional: seeds 21 and 42 for relevance and event_type (about 2 x 2 x 10-25 min on an L4)
for seed in (21, 42):
    train('relevance', f'{J}/relevance', f'relevance_joint_seed{seed}', extra=f'--seed {seed}')
    train('event_type', f'{J}/event_type', f'event_type_joint_seed{seed}', extra=f'--seed {seed}')
    analyse('relevance', f'relevance_joint_seed{seed}', f'{J}/relevance'); analyse('event_type', f'event_type_joint_seed{seed}', f'{J}/event_type')"""))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "accelerator": "GPU", "colab": {"provenance": []},
      "newsintel_status": "PENDING", "pinned_commit": PIN}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "retrain_v4_joint_colab.ipynb").write_text(json.dumps(nb, indent=1) + "\n"); print("wrote notebook", len(cells), "cells; pinned", PIN)
