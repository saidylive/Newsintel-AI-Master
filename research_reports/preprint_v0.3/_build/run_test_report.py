"""Run the relevant test groups and write a machine-readable test report (counts, skips with reasons, environment).
usage: python research_reports/preprint_v0.3/_build/run_test_report.py <out.json>"""
import json, platform, re, subprocess, sys, time
GROUPS = {
 "existing_staging_serving": ["tests", "newsintel_staging/tests", "newsintel_serving/tests"],
 "v0.2_tools": ["tests/test_gold300_agreement.py", "tests/test_gold300_evaluate.py", "tests/test_gold300_export_validate.py", "tests/test_gold300_sampling.py", "tests/test_e2e_v2.py", "tests/test_audit_leakage.py", "tests/test_baselines.py", "tests/test_bench_inference.py"],
 "v0.3_new": ["tests/test_data_splits_*.py", "tests/test_e2e_protocols.py", "tests/test_validate_evaluator.py", "tests/test_gold300_pilot_v03.py", "tests/test_proxy_and_retrain_v3.py"],
}
import glob
def expand(paths):
    out = []
    for p in paths: out += sorted(glob.glob(p)) if "*" in p else [p]
    return [p for p in out if glob.glob(p) or p in ("tests", "newsintel_staging/tests", "newsintel_serving/tests")]
res = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": platform.python_version(), "platform": platform.platform(), "cpu_count": __import__("os").cpu_count(), "packages": {}, "groups": {}}
for m in ("numpy", "pandas", "sklearn", "scipy", "pyarrow", "torch", "transformers", "datasets", "onnxruntime", "pytest"):
    try: res["packages"][m] = __import__(m).__version__
    except Exception: res["packages"][m] = None
for g, paths in GROUPS.items():
    ps = expand(paths)
    if g == "existing_staging_serving": ps = ["tests", "newsintel_staging/tests", "newsintel_serving/tests"]
    ign = []
    if g == "existing_staging_serving":  # new files under tests/ are counted in their own groups
        ign = [f"--ignore={p}" for grp in ("v0.2_tools", "v0.3_new") for p in expand(GROUPS[grp])]
    r = subprocess.run([sys.executable, "-m", "pytest", *ps, *ign, "-q", "--no-header", "-p", "no:cacheprovider", "-rs"], capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    summ = next((l for l in reversed(tail) if re.search(r"\d+ (passed|failed|error)", l)), "")
    nums = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|warnings?)", summ)}
    skips = [l for l in tail if l.startswith("SKIPPED")]; fails = [l for l in tail if l.startswith(("FAILED", "ERROR"))]
    res["groups"][g] = {"paths": ps if g != "existing_staging_serving" else ps, "summary_line": summ, "counts": nums, "skipped": skips[:20], "failed": fails[:30], "returncode": r.returncode}
json.dump(res, open(sys.argv[1], "w"), indent=2); print(json.dumps({g: v["counts"] for g, v in res["groups"].items()}, indent=1))
