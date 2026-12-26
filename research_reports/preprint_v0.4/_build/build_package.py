#!/usr/bin/env python
"""Build NewsIntel_Preprint_Validation_v0.4.zip + 18_ARTIFACT_MANIFEST.json.
Safety gates (hard fail): credential patterns, private-path leakage, files from private dirs, weights/parquet/npz, Bengali text outside the
allow-listed annotation guideline (synthetic examples only)."""
import datetime, hashlib, json, pathlib, re, subprocess, sys, zipfile
root = pathlib.Path(__file__).resolve().parents[3]; pk = root / "research_reports/preprint_v0.4"
sh = lambda *a: subprocess.check_output(["git", "-C", str(root), *a], text=True).splitlines()
SECRET = re.compile(r"gsk_[A-Za-z0-9]{10}|sk-[A-Za-z0-9]{20}|sk-or-[A-Za-z0-9-]{10}|hf_[A-Za-z0-9]{20}|AIza[0-9A-Za-z_-]{20}|BEGIN (RSA|OPENSSH|PRIVATE)|api[_-]?key['\" :=]+[A-Za-z0-9]{16}", re.I)
BENGALI = re.compile(r"[\u0980-\u09FF]")
BN_OK = {"research_reports/preprint_v0.4/bn_ner_gold/ANNOTATION_GUIDELINES_bn_ner.md", "research_reports/preprint_v0.4/GOLD300_DECISIONS_FOR_APPROVAL.md", "research_reports/preprint_v0.4/GOLD300_DECISIONS.json"}   # synthetic / generic terms only (reviewed by hand)
BAD_EXT = (".safetensors", ".onnx", ".bin", ".pt", ".parquet", ".npz", ".npy", ".zip", ".pkl")
SCRX = re.compile(r"/tmp/[a-z]+-0/s/\d+/scratchpad[^\s'\"`)]*")   # session scratch paths
for p in pk.rglob("*"):   # scrub scratch paths in text files (they are noise, not content)
    if p.is_file() and p.suffix in (".md", ".json", ".csv", ".py", ".txt") and p.name != "build_package.py":
        t = p.read_text(encoding="utf-8", errors="ignore")
        if SCRX.search(t):
            p.write_text(SCRX.sub("<SCRATCH>", t), encoding="utf-8")
cand = [p for p in sorted(pk.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.name != "18_ARTIFACT_MANIFEST.json"]
tracked = set(sh("ls-files")) | set(sh("ls-files", "-o", "--exclude-standard"))
code_roots = ("ml/data_splits/", "ml/evaluation/", "ml/training/retrain_v3", "ml/training/_span_metrics.py")
code = sorted(p for p in tracked if (p.startswith(code_roots) or (p.startswith("tests/") and re.search(r"test_(joint|data_splits|bn_ner|merge|retrain|proxy|fp32|e2e|validate|audit|baselines|bench|gold300)", p))) and p.endswith((".py", ".md", ".json")) and "__pycache__" not in p)
problems = []
for p in cand:
    rel = str(p.relative_to(root))
    if p.suffix in BAD_EXT: problems.append(("forbidden extension", rel))
    if "_PRIVATE" in rel or "PRIVATE" in p.name: problems.append(("private name", rel))
    if p.suffix in (".md", ".json", ".csv", ".py", ".txt", ".ipynb", ".jsonl"):
        t = p.read_text(encoding="utf-8", errors="ignore")
        if SECRET.search(t): problems.append(("secret pattern", rel))
        if SCRX.search(t) and p.name != "build_package.py": problems.append(("scratch path", rel))
        if BENGALI.search(t) and rel not in BN_OK: problems.append(("Bengali text", rel))
for rel in code:
    t = (root / rel).read_text(encoding="utf-8", errors="ignore")
    if SECRET.search(t): problems.append(("secret pattern", rel))
if problems:
    for pr in problems: print("BLOCKED:", *pr)
    sys.exit(1)
sha = lambda b: hashlib.sha256(b).hexdigest()
man = {"package": "NewsIntel_Preprint_Validation_v0.4", "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "repo": "https://github.com/saidylive/Newsintel-AI-Master", "base_commit_head": sh("rev-parse", "HEAD")[0], "branch": sh("branch", "--show-current")[0],
       "audited_code_base_commit": "a34edb49dbd99d6f91d325ebfeccdb3842ba87f3", "code_commit": __import__("os").environ.get("CODE_COMMIT", "UNSET"),
       "note": "code_commit is the commit containing the v0.4 code, reports and manifests; the pinned Colab notebook is committed on top of it. sha256 pins content. No article text, credentials, model weights, split files with text, keys or annotator exports are included. Bengali characters appear only in the synthetic examples of the annotation guideline.",
       "report_files": [{"path": str(p.relative_to(pk)), "bytes": p.stat().st_size, "sha256": sha(p.read_bytes())} for p in cand],
       "code_files": [{"path": r, "bytes": (root / r).stat().st_size, "sha256": sha((root / r).read_bytes())} for r in code],
       "not_included": ["model weights/checkpoints", "article text and private split files", "llm_calls.jsonl", "evaluator review key, reviewer files, Gold-300 keys and annotator exports", "Bengali NER annotator export and key", "Colab share files (pending)", "v0.2/v0.3 packages (separate zips)"],
       "status_legend": ["RECOMPUTED", "RECORDED", "PROVISIONAL", "PENDING", "BLOCKED"]}
(pk / "18_ARTIFACT_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
out = root / "research_reports/NewsIntel_Preprint_Validation_v0.4.zip"
if out.exists(): out.unlink()
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in cand + [pk / "18_ARTIFACT_MANIFEST.json"]: z.write(p, "NewsIntel_Preprint_Validation_v0.4/" + str(p.relative_to(pk)))
    for r in code: z.write(root / r, "NewsIntel_Preprint_Validation_v0.4/code/" + r)
print(len(cand), "report files;", len(code), "code files ->", out, round(out.stat().st_size / 1e6, 2), "MB")
