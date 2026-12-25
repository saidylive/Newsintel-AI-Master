import hashlib, json, pathlib, subprocess, datetime
root = pathlib.Path(__file__).resolve().parents[3]; pk = root / "research_reports/preprint_v0.3"
sh = lambda *a: subprocess.check_output(["git", "-C", str(root), *a], text=True).splitlines()
new = sorted(set(sh("ls-files", "-o", "--exclude-standard") + sh("diff", "--cached", "--name-only", "--diff-filter=A") + sh("diff", "--name-only")))
code = [p for p in new if (p.startswith(("ml/", "tests/")) and p.endswith((".py", ".md", ".xml", ".json")) and "__pycache__" not in p)]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = [p for p in sorted(pk.rglob("*")) if p.is_file() and p.name != "18_ARTIFACT_MANIFEST.json" and "__pycache__" not in p.parts]
man = {"package": "NewsIntel_Preprint_Validation_v0.3", "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "repo": "https://github.com/saidylive/Newsintel-AI-Master",
       "base_commit": sh("rev-parse", "HEAD")[0], "branch": sh("branch", "--show-current")[0],
       "note": "All v0.2 and v0.3 tooling is UNTRACKED/uncommitted; sha256 pins content. The package contains no article text, credentials, model weights or private keys. Private bundles (reviewer cases, Gold-300 annotator files, keys) are delivered separately and are not listed here.",
       "report_files": [{"path": str(p.relative_to(pk)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in files],
       "code_files": [{"path": p, "bytes": (root / p).stat().st_size, "sha256": sha(root / p)} for p in code],
       "not_included": ["model weights/checkpoints", "article text and split files with text", "llm_calls.jsonl", "evaluator review key / Gold-300 keys and annotator exports (private bundles)", "Drive raw report files"],
       "evidence_status_legend": ["VERIFIED", "RECOMPUTED", "HUMAN-VALIDATED (none)", "HISTORICAL", "PROVISIONAL", "MISSING", "PLANNED"]}
(pk / "18_ARTIFACT_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n"); print(len(man["report_files"]), "report files;", len(man["code_files"]), "code files")
