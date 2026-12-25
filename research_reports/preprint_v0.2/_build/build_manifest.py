import hashlib, json, pathlib, subprocess, datetime
root = pathlib.Path(__file__).resolve().parents[3]; pk = root / "research_reports/preprint_v0.2"
tools = [root / p for p in ["ml/evaluation/e2e_v2.py", "ml/evaluation/audit_leakage.py", "ml/evaluation/baselines.py", "ml/evaluation/bench_inference.py"]]
tools += sorted((root / "ml/evaluation/gold300").glob("*")) + sorted(root.glob("tests/test_gold300_*.py")) + [root / "tests" / f for f in ["gold300_synth.py", "test_e2e_v2.py", "test_audit_leakage.py", "test_baselines.py", "test_bench_inference.py"]]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = [p for p in sorted(pk.rglob("*")) if p.is_file() and p.name != "18_ARTIFACT_MANIFEST.json" and "__pycache__" not in p.parts]
man = {"package": "NewsIntel_Preprint_Evidence_v0.2", "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "repo": "https://github.com/saidylive/Newsintel-AI-Master", "base_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
       "note": "New tooling files are UNTRACKED (not committed); sha256 pins their content. No article text, credentials or private data are included. Drive source files used for drive_results/ were downloaded to a scratch directory outside the repo and package; their identities are listed below.",
       "drive_source_folder": {"url": "https://drive.google.com/drive/folders/1TYrFvEgCff0l2rGMoiof4jgIn539Vmhs", "folder_name": "generic (reports/generic)",
          "files_seen": ["01_dataset_download_report.csv", "e2e_eval_summary.json", "event_type_metrics.json", "evidence_confusion.png", "evidence_metrics.json", "evidence_test_predictions.parquet", "inference_benchmark.json", "json_field_errors.csv", "ner_errors.csv", "ner_per_label_metrics.csv", "ner_test_metrics.json", "ner_test_predictions.jsonl", "pipeline_funnel.json", "re_confusion_matrix.png", "re_errors.csv", "re_per_relation_metrics.csv", "re_test_metrics.json", "relevance_confusion.png", "relevance_metrics.json"]},
       "report_files": [{"path": str(p.relative_to(pk)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in files],
       "new_code_files": [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in tools if p.is_file()],
       "external_artifacts_not_included": ["Drive: models/generic/*, data/distill/*, data/generic/processed/*, data/staging/*, data/llm_calls/llm_calls.jsonl", "Hugging Face weights saidylive/newsintel-*", "Drive reports/generic raw files (kept outside the package; contain text)"]}
(pk / "18_ARTIFACT_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
print(len(man["report_files"]), len(man["new_code_files"]))
