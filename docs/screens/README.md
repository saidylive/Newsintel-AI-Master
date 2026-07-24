# Screenshots

The images here are wired into the root [README](../../README.md). The current
files are **placeholders** — replace each with a real capture of the running app,
keeping the same filename so the README picks it up automatically.

## What to capture

| File | Page | What it should show |
|---|---|---|
| `overview.png` | `/overview` | The Global Intelligence Dashboard: 8,351 incidents, the stat row (with the realistic casualty totals — deaths ~39k, **not** 3.3M), and the four charts. |
| `evidence-view.png` | `/events/<id>` → click **Full article** | **The money shot.** The structured event, then the original Bengali article body with the evidence sentences highlighted in yellow. Use an incident with several highlights — `incident__a8c8870c4b36e1` (Noakhali, 5 highlighted) is a good one. |
| `model-evaluation.png` | `/ml/reports` | The five model cards with real metrics and the silver-label banner. Expand one per-label table for depth. |
| `model-registry.png` | `/ml/models` | The registry cards — HF repos, bundle versions, label taxonomy. |

## How to capture

The dashboard needs the pipeline parquets, which are git-ignored. Point the
backend at a data root that has them (the training Drive, or a local pipeline
run) via `NEWSINTEL_ROOT`:

```bash
# terminal 1 — backend (127.0.0.1 avoids clashing with a Docker stack on :8000)
cd apps/backend
NEWSINTEL_ROOT=/path/to/data-root .venv/bin/uvicorn app.main:app --port 8000 --host 127.0.0.1

# terminal 2 — frontend
cd apps/frontend
npm run build && npm start        # http://localhost:3000
```

Then capture each page (macOS: ⌘⇧4, or a full-page browser screenshot extension)
at a consistent width (~1440px), light mode, and save into this directory with
the filenames above.

## Guidelines

- Light mode, consistent width, no browser chrome if possible.
- No real personal data beyond what the public news articles already contain —
  and never anything that would identify a private individual.
- Keep casualty numbers realistic in the shot (the outlier guard is in place, so
  a fresh capture will already show ~39k deaths, not the old 3.3M).
- Optimise the PNGs before committing (e.g. `pngquant`, or export at moderate
  quality) — the old hero was 1.4 MB; aim for a few hundred KB.
