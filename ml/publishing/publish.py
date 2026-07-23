#!/usr/bin/env python
"""Publish the distilled generic-IE models to Hugging Face as versioned bundles.

Builds a self-describing bundle per model (ONNX + tokenizer + thresholds +
``model_manifest.json``) and, with ``--publish``, pushes each to a **private**
HF repo tagged by version. Dry-run by default: it prints exactly what it would
create/upload and touches nothing remote.

Run it where the models live (Colab with Drive mounted, or a local checkout):

    # dry run — see the plan, write manifests locally, upload nothing
    python ml/publishing/publish.py --namespace <hf-user-or-org>

    # actually publish (private repos), version = current git SHA
    python ml/publishing/publish.py --namespace <hf-user-or-org> --publish

    # a subset, explicit version, keep repos private
    python ml/publishing/publish.py --namespace me --models relevance event_type --version v1

Versioning: the git short-SHA of the repo, or a content hash of the artifacts
when there's no git checkout (e.g. models on Drive). Never floats.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def _repo_root() -> Path:
    env = os.environ.get("NEWSINTEL_ROOT")
    if env:
        return Path(env)
    drive = Path("/content/drive/MyDrive/newsintel-ai")
    if drive.exists():
        return drive
    # Walk up to the repo root rather than counting directories: these scripts
    # moved from scripts/ to ml/{publishing,inference}/ in the monorepo
    # restructure, and a hard-coded depth silently resolves to the wrong root.
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "newsintel_staging").is_dir():
            return parent
    return here.parents[2]


def _resolve_hf_token(root: Path) -> tuple[str | None, str]:
    """Return (token, source). Source is reported so a STALE token shadowing a
    fresh one is obvious — an old read token in env/.env silently beating an
    `hf auth login` write token is the #1 cause of a 403 here."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"], "env HF_TOKEN"
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok, "colab secret"
    except Exception:
        pass
    for c in (os.environ.get("HF_ENV_FILE"), root / ".env", root / "apps/backend/.env",
              root / "data/llm_calls/.env"):
        if c and Path(c).exists():
            for line in Path(c).read_text().splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN") and "=" in line:
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if tok:
                        return tok, str(c)
    # `hf auth login` stores a token outside the repo — works from a terminal,
    # where the Colab secret store is unreachable.
    try:
        from huggingface_hub import get_token
        tok = get_token()
        if tok:
            return tok, "hf auth login"
    except Exception:
        pass
    return None, "none"


def _git_sha(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip() or None
    except Exception:
        return None


def main() -> int:
    root = _repo_root()                                  # where models/ + .env live
    # import the library from THIS script's checkout, not from the data root —
    # models may live on Drive while the code lives in the repo (or vice versa).
    for p in (*Path(__file__).resolve().parents[1:4], root):
        if (p / "newsintel_staging").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from newsintel_staging.extract import model_card as MC
    from newsintel_staging.extract import registry as R

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", help="HF user or org (required to publish)")
    ap.add_argument("--models", nargs="*", default=list(R.MODEL_SPECS),
                    choices=list(R.MODEL_SPECS), help="subset to process (default: all)")
    ap.add_argument("--version", help="override version (default: git SHA / content hash)")
    ap.add_argument("--publish", action="store_true", help="actually push to HF (default: dry run)")
    ap.add_argument("--public", action="store_true", help="publish PUBLIC repos (default: private)")
    ap.add_argument("--license", default="cc-by-nc-4.0", help="license id for the model cards")
    ap.add_argument("--reports-root", default=None,
                    help="dir holding the notebooks' *_metrics.json (default: <root>/reports/generic)")
    ap.add_argument("--include-pytorch", action="store_true",
                    help="also upload the full PyTorch model dir (bigger; for retraining)")
    args = ap.parse_args()

    models_root = root / "models" / "generic"
    reports_root = Path(args.reports_root) if args.reports_root else (root / "reports" / "generic")
    created_utc = datetime.now(UTC).isoformat(timespec="seconds")
    git_sha = _git_sha(root)

    print(f"repo root   : {root}")
    print(f"models root : {models_root}  {'(exists)' if models_root.exists() else '(MISSING)'}")
    print(f"mode        : {'PUBLISH' if args.publish else 'DRY RUN (nothing uploaded)'}")
    print(f"visibility  : {'PUBLIC' if args.public else 'private'}")
    print(f"git sha     : {git_sha or '(no git checkout — will use content hash)'}")
    print("=" * 78)

    plans = []
    for name in args.models:
        spec = R.MODEL_SPECS[name]
        b = R.discover(models_root, spec)
        # Version the artifact serving ACTUALLY loads (INT8), not the fp32
        # quantization intermediate — otherwise pruning fp32 would mint a new
        # version for byte-identical weights.
        served = b.onnx_int8 or b.onnx_fp32
        version = args.version or git_sha or (
            R.content_hash([served]) if served else "unversioned")
        repo_id = f"{args.namespace}/{spec.hf_slug}" if args.namespace else f"<namespace>/{spec.hf_slug}"
        metrics = MC.load_metrics(reports_root, spec)
        manifest = R.build_manifest(b, version=version, repo_id=repo_id,
                                    created_utc=created_utc, metrics=metrics)

        status = "OK" if b.ok else "INCOMPLETE"
        print(f"\n[{name}]  {spec.stage}")
        print(f"  status    : {status}   version={version}")
        print(f"  labels    : {b.labels}")
        print(f"  onnx      : int8={b.onnx_int8.name if b.onnx_int8 else '—'}  "
              f"fp32={b.onnx_fp32.name if b.onnx_fp32 else '—'}")
        print(f"  thresholds: {b.thresholds if b.thresholds else '—'}")
        print(f"  repo_id   : {repo_id}")
        for w in b.warnings:
            print(f"  !! {w}")

        # write the manifest next to the artifacts (into the onnx bundle dir if present)
        bundle_dir = b.onnx_dir or (models_root / spec.pytorch_dir)
        if bundle_dir.exists():
            mpath = R.write_manifest(bundle_dir, manifest)
            card = MC.build_card(manifest, repo_id=repo_id, metrics=metrics,
                                 license_id=args.license, spec=spec)
            (bundle_dir / "README.md").write_text(card)
            print(f"  manifest  : wrote {mpath.name} + README.md "
                  f"(metrics: {'yes' if metrics else 'MISSING — card says so'})")
        else:
            print("  manifest  : SKIPPED (no bundle dir on disk)")
        plans.append((name, spec, b, manifest, repo_id, version, bundle_dir))

    ok = [p for p in plans if p[2].ok]
    print("\n" + "=" * 78)
    print(f"bundles ready: {len(ok)}/{len(plans)}")

    if not args.publish:
        print("\nDRY RUN — no repos created, nothing uploaded. Re-run with --publish "
              "and --namespace <you> to push the ready bundles.")
        return 0

    if not args.namespace:
        print("\nERROR: --publish requires --namespace <hf-user-or-org>.")
        return 2
    token, tok_src = _resolve_hf_token(root)
    if not token:
        print("\nERROR: no HF token found (env / Colab secret / .env / hf auth login).\n"
              "       Fix: hf auth login   then   export HF_TOKEN=$(hf auth token)")
        return 2
    print(f"\ntoken source: {tok_src}   (…{token[-4:]})")

    from huggingface_hub import HfApi
    api = HfApi(token=token)

    # Preflight: a read-only token or a namespace you don't own both fail at
    # create_repo with an opaque 403. Check identity + scope first and say why.
    try:
        me = api.whoami()
    except Exception as exc:
        print(f"\nERROR: HF token rejected ({exc}). Create a WRITE token at "
              f"https://huggingface.co/settings/tokens")
        return 2
    user = me.get("name")
    orgs = [o.get("name") for o in me.get("orgs", []) if o.get("name")]
    role = (me.get("auth", {}).get("accessToken", {}) or {}).get("role")
    print(f"\nHF identity: {user}   orgs: {orgs or '—'}   token role: {role or 'unknown'}")
    if args.namespace not in ([user] + orgs):
        print(f"\nERROR: token belongs to '{user}' (orgs: {orgs or 'none'}) — it cannot create "
              f"repos under '{args.namespace}'.\n"
              f"       Re-run with --namespace {user}"
              + (f"  (or one of: {', '.join(orgs)})" if orgs else ""))
        return 2
    if role == "read":
        print("\nERROR: this is a READ token — repo creation needs WRITE.\n"
              "       Create one at https://huggingface.co/settings/tokens "
              "(role 'write', or fine-grained with write access to repos).")
        return 2

    print(f"\nPublishing {len(ok)} bundle(s) as {'PUBLIC' if args.public else 'private'} repos …")
    for name, spec, b, _manifest, repo_id, version, bundle_dir in ok:
        try:
            api.create_repo(repo_id, private=not args.public, exist_ok=True, repo_type="model")
        except Exception as exc:
            print(f"  ✗ {repo_id}: cannot create ({exc.__class__.__name__}). "
                  f"Check the token has WRITE scope for this namespace.")
            continue
        # upload_folder ADDS/UPDATES but never deletes. If the fp32 graph was
        # pruned locally, tell the Hub to drop it too — otherwise the remote repo
        # keeps carrying ~1.1GB that serving never loads.
        delete_patterns = None
        if not (bundle_dir / "model.onnx").exists() and (bundle_dir / "model_int8.onnx").exists():
            delete_patterns = ["model.onnx"]
        api.upload_folder(repo_id=repo_id, folder_path=str(bundle_dir),
                          commit_message=f"{name} bundle {version}",
                          delete_patterns=delete_patterns)
        if delete_patterns:
            print("    (also removing remote model.onnx — fp32 pruned locally)")
        if args.include_pytorch:
            pt = b.root / spec.pytorch_dir
            if pt.exists():
                api.upload_folder(repo_id=repo_id, folder_path=str(pt), path_in_repo="pytorch",
                                  commit_message=f"{name} pytorch {version}")
        try:
            api.create_tag(repo_id, tag=version, exist_ok=True)
        except Exception as exc:
            print(f"  ({name}) tag {version} skipped: {exc}")
        print(f"  ✓ {repo_id}  @ {version}")
    print("\nDone. Serving pulls a PINNED revision:  "
          "hf_hub_download(repo_id, filename='model_manifest.json', revision='<version>')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
