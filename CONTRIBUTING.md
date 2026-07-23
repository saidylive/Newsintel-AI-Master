# Contributing to NewsIntel AI

Thanks for your interest. This is primarily a personal research and portfolio
project, but issues, corrections, and well-scoped pull requests are welcome.

## Ground rules

1. **Never commit secrets.** No `.env`, API keys, Hugging Face tokens, database
   passwords, or cloud credentials. `.gitignore` blocks the common cases, but
   the final check is yours.
2. **Never commit model weights or datasets.** Weights belong in the Hugging
   Face repositories listed in [`model_registry.yaml`](model_registry.yaml).
   Corpora belong outside the repo — see [`data/README.md`](data/README.md).
3. **Never commit raw news article text.** The source corpus is under the
   publisher's copyright and is not redistributable. Only synthetic or
   explicitly redistributable samples go in `data/samples/`.

## Repository layout

See [Repository structure](README.md#repository-structure) in the README, and
[`docs/architecture/system-overview.md`](docs/architecture/system-overview.md)
for how the pieces fit together.

## Development setup

```bash
make setup
```

This creates the Python environment, installs the backend and ML dependencies,
and installs the frontend's npm packages. See
[`docs/development-setup.md`](docs/development-setup.md) for the manual steps
and version requirements.

## Before you open a pull request

```bash
make lint
make test
```

Both must pass. `make test` runs the backend, staging-pipeline, serving, and
NLP suites.

## Style

- **Python** — Ruff, line length 100, target 3.11. Prefer
  `@dataclass(slots=True, frozen=True)` for report/spec objects and Pydantic
  models for anything crossing a process or file boundary.
- **TypeScript** — the frontend is TypeScript-only. Do not add new `.jsx` or
  `.js` files under `apps/frontend/src`.
- **Comments** explain *why*, not *what*. Prefer a short comment on a
  non-obvious constraint over a paragraph restating the code.

## The frontend lockfile is generated on Linux

`apps/frontend/package-lock.json` must be regenerated with:

```bash
make lockfile
```

**Do not commit a lockfile produced by a bare `npm install` on macOS or
Windows.** npm prunes optional dependencies that do not apply to the current
platform out of the lockfile, so a macOS-generated lock omits packages that
Linux CI requires. CI then fails with:

```
npm error `npm ci` can only install packages when your package.json and
npm error package-lock.json ... are in sync.
npm error Missing: @emnapi/core@1.11.2 from lock file
```

`make lockfile` runs `npm install` inside the same `node:20` image CI uses, so
the result is valid on every platform. It has been verified against Node 20, 22
and 24.

If you only need to install dependencies, use `npm ci` (or `make setup-frontend`)
— it installs from the lock without rewriting it.

## Notebooks are generated, not hand-edited

The Colab training notebooks under `notebooks/colab_generic_ie/` are **build
artifacts**. Their source of truth is the Python modules under `ml/`. To change
training behaviour, edit the module and regenerate:

```bash
make notebooks
```

Editing a `.ipynb` directly will be overwritten on the next build.

## Changing a model

Any change to a model's inputs, outputs, labels, or thresholds must also update:

1. Its `ModelSpec` in [`ml/common/registry.py`](ml/common/registry.py)
2. Its entry in [`model_registry.yaml`](model_registry.yaml)
3. Its module README under `ml/models/<model>/README.md`
4. The serving adapter in `newsintel_serving/`

The registry is the contract shared by training, publishing, and serving. If
they disagree, serving breaks silently at inference time rather than loudly at
load time.

## Commit messages

Imperative mood, one concern per commit. Reference the affected area:

```
ml/ner: raise max_length to 512 for long Bengali reports
apps/backend: return 422 with field detail on invalid promotion payload
```

## Reporting security issues

Do not open a public issue. See [`SECURITY.md`](SECURITY.md).
