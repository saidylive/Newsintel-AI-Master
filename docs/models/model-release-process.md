# Model release process

How a trained model becomes a published Hugging Face repository, and what keeps
the code, the registry, and the weights from drifting apart.

## Division of responsibility

| | GitHub (this repository) | Hugging Face (five repositories) |
|---|---|---|
| Training code | ✅ authoritative | ❌ never copied |
| Evaluation code | ✅ authoritative | ❌ |
| Configs | ✅ authoritative | ✅ mirrored into the bundle |
| Weights | ❌ never committed | ✅ authoritative |
| Tokenizer | ❌ | ✅ |
| Label maps, thresholds | ✅ as source | ✅ as artifact |
| Model card | generated from here | ✅ published |

There are **not** five GitHub repositories. There is one engineering repository
and five release repositories. Each model card links back to the training
script, evaluation script, config, and documentation here.

## The bundle contract

A published bundle is **self-describing**: a serving process can use it with no
access to the training code.

```
model_int8.onnx          the graph serving actually loads
model.onnx               fp32 — quantization intermediate (optional)
tokenizer.json + config  tokenizer artifacts
*_threshold(s).json      tuned decision thresholds, where applicable
model_manifest.json      task, labels, thresholds, max_length, decision rule
README.md                the model card
```

`model_manifest.json` is the contract. It carries `schema_version`, and
`newsintel_serving` refuses to load a manifest whose version it does not
support — a mismatch fails loudly at load time instead of silently producing
wrong decisions at inference time.

## Registry as single source of truth

```mermaid
flowchart LR
    spec["ml/common/registry.py<br/>MODEL_SPECS"]
    yaml["model_registry.yaml"]
    pub["ml/publishing/publish.py"]
    manifest["model_manifest.json"]
    serve["newsintel_serving"]

    spec -->|"--write"| yaml
    spec --> pub --> manifest --> serve
    yaml -.->|"make registry (CI)"| spec
```

`MODEL_SPECS` declares each model's artifact layout and inference contract.
`model_registry.yaml` is generated from it:

```bash
make registry          # verify the YAML matches the code — fails on drift
make registry-write    # regenerate it
```

Hand-written fields (`display_name`, `metrics`, `languages`, `license`) are
preserved across regeneration; generated fields are overwritten.

## Releasing

### 1. Train and evaluate

```bash
make train    MODEL=named_entity_recognition
make evaluate MODEL=named_entity_recognition
```

Evaluation must write the metrics file the model's `ModelSpec` declares
(`metrics_file`), because the publisher embeds it in the model card. The
filename is part of the contract.

### 2. Export to ONNX

```bash
python ml/inference/export_onnx.py          # all five → INT8 ONNX
python ml/inference/prune_fp32_onnx.py      # dry run: what fp32 could be dropped
```

Pruning is guarded: it refuses to delete an fp32 graph unless a plausibly sized
INT8 graph sits beside it, so a truncated quantization cannot leave you with
nothing.

### 3. Dry run — always first

```bash
make publish MODEL=named_entity_recognition DRY_RUN=1
```

Dry run is the default. It validates artifacts, writes manifests and model
cards locally, prints the plan, and uploads nothing. It also reports **which
source the Hugging Face token came from** — a stale read-scope token in `.env`
shadowing a fresh write-scope one from `hf auth login` is the most common cause
of an otherwise mysterious 403.

Read the output before proceeding. `status: INCOMPLETE` means artifacts are
missing; publishing would create a broken repository.

### 4. Publish

```bash
make publish MODEL=named_entity_recognition DRY_RUN=0
```

Repositories are **private by default**. Pass `--public` explicitly to release
publicly, and only after confirming the model card's limitations section is
accurate.

## Versioning

Version = the repository's git short-SHA, or a content hash of the served
artifact when there is no checkout (models on Google Drive). It never floats.

The hash covers the **INT8** graph — the one serving loads — not the fp32
intermediate. Otherwise pruning fp32 would mint a new version for
byte-identical weights.

## Credentials

Never hard-coded. Resolution order:

1. `HF_TOKEN` environment variable
2. Colab secret store
3. `.env` → `apps/backend/.env` → `data/llm_calls/.env`
4. `hf auth login`

The chosen source is always printed. See [SECURITY.md](../../SECURITY.md).

## What must never be uploaded

- Raw news article text (copyright — see [../datasets/data-governance.md](../datasets/data-governance.md))
- Training logs, checkpoints, optimizer state
- `.env` files or anything derived from them
- Private annotations or any personal information

`publish.py` uploads only the resolved bundle artifacts, never a directory
sweep. `--include-pytorch` is opt-in and adds only the model directory.

## Release checklist

- [ ] Evaluation run and metrics file written
- [ ] `make registry` passes
- [ ] ONNX exported; INT8 present and plausibly sized
- [ ] Dry run reviewed; status `OK` for the model
- [ ] Token source is the write-scope one you expect
- [ ] Model card limitations section reflects reality, not aspiration
- [ ] Metrics in the card come from a real run, not a placeholder
- [ ] `model_registry.yaml` metrics updated from `TBD`
