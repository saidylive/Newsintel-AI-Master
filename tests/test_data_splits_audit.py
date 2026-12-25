"""Synthetic tests: v3 audit detects leakage, manifests are deterministic and materialize round-trips."""
from __future__ import annotations

import json

import pandas as pd

from ml.data_splits.__main__ import main as splits_main
from ml.data_splits.manifest import dumps_manifest, read_manifest
from ml.evaluation import audit_leakage_v3 as av

from data_splits_synth import _ner_df, _re_df

BN = "সাভারে ট্রাকের ধাক্কায় তিনজন নিহত হয়েছেন"


def _parts(df, mapping=None):
    if mapping is None:
        return {p: df[df["orig_split"] == p].drop(columns=["orig_split"]) for p in ("train", "valid", "test")}
    return {p: df.loc[ids].drop(columns=["orig_split"]) for p, ids in mapping.items()}


def test_audit_flags_ner_leaks_in_original_and_clears_after_v3():
    from ml.data_splits.split_ner import build_ner_split
    df = _ner_df()
    before = av.audit_view("ner", _parts(df))
    assert before["checks"]["token_sequence_duplicates"]["status"] == "FAIL"
    assert before["checks"]["exact_text_duplicates"]["status"] == "FAIL"
    res = build_ner_split(df, seed=3)
    after = av.audit_view("ner", _parts(df, res.partitions))
    for name in ("token_sequence_duplicates", "exact_text_duplicates", "near_duplicates",
                 "external_partition_violations", "conflicting_annotations", "normalization_collisions"):
        assert after["checks"][name]["status"] == "PASS", name
    assert after["overall"]["leakage_free_claim"] is False        # provenance checks can never pass
    assert "derived_from_test" in after["overall"]["not_run"]


def test_audit_detects_wikiann_partition_violation():
    df = pd.DataFrame([
        {"tokens": ["a", "b"], "tags": ["O", "O"], "lang": "en", "source": "wikiann_test", "orig_split": "train"},
        {"tokens": ["c", "d"], "tags": ["O", "O"], "lang": "en", "source": "wikiann_train", "orig_split": "test"},
        {"tokens": ["e", "f"], "tags": ["O", "O"], "lang": "en", "source": "wikiann_validation", "orig_split": "valid"}])
    r = av.audit_view("ner", _parts(df))
    c = r["checks"]["external_partition_violations"]
    assert c["status"] == "FAIL" and c["counts"]["violating_rows"] == 2


def test_audit_re_sentence_overlap_before_after_and_no_text_in_report():
    from ml.data_splits.split_re import build_re_split
    df = _re_df()
    before = av.audit_view("re", _parts(df))
    assert before["checks"]["sentence_overlap"]["status"] == "FAIL"
    assert before["checks"]["sentence_overlap"]["counts"]["per_partition"]["test"]["rate_in_train"] > 0.5
    res = build_re_split(df, seed=4)
    after = av.audit_view("re", _parts(df, res.partitions))
    for name in ("sentence_overlap", "re_triple_overlap", "near_duplicates", "normalization_collisions"):
        assert after["checks"][name]["status"] == "PASS", name
    assert after["checks"]["id_overlap"]["status"] == "STRUCTURAL_RISK"
    dumped = json.dumps(after, ensure_ascii=False)
    assert "বন্যায়" not in dumped and "sentence number" not in dumped


def test_near_duplicate_detection_threshold_param():
    base = " ".join(f"t{j}" for j in range(60))
    variant = base.replace("t20", "ZZ")
    mk = lambda t: pd.DataFrame({"text": [t], "relation": ["X"], "head_text": ["h"], "tail_text": ["t"], "source": ["s"]})
    parts = {"train": mk(base), "valid": mk(variant), "test": mk("unrelated words only here for sure ok yes no")}
    assert av.audit_view("re", parts)["checks"]["near_duplicates"]["status"] == "FAIL"
    strict = av.audit_view("re", parts, params={"near_threshold": 0.99})
    assert strict["checks"]["near_duplicates"]["status"] == "PASS"


def test_normalization_collision_and_conflict_detection():
    mk = lambda toks, tags: pd.DataFrame({"tokens": [toks], "tags": [tags], "lang": ["en"], "source": ["newsintel_silver"]})
    parts = {"train": mk(["Dhaka", "City!"], ["B-LOCATION", "I-LOCATION"]),
             "valid": mk(["dhaka", "city"], ["O", "O"]), "test": mk(["x"], ["O"])}
    r = av.audit_view("ner", parts)
    assert r["checks"]["normalization_collisions"]["counts"]["keys"] == 1
    assert r["checks"]["exact_text_duplicates"]["status"] == "FAIL"      # normalised key shared
    assert r["checks"]["token_sequence_duplicates"]["status"] == "PASS"  # raw tokens differ
    parts2 = {"train": mk(["a", "b"], ["O", "O"]), "valid": mk(["a", "b"], ["B-ORG", "O"]), "test": mk(["q"], ["O"])}
    assert av.audit_view("ner", parts2)["checks"]["conflicting_annotations"]["status"] == "FAIL"


def test_articles_incident_and_prefix_checks():
    def mk(rows):
        return pd.DataFrame(rows, columns=["article_id", "text", "combo", "incidents", "suffix", "prefix", "language"])
    tr = mk([("kaggle__h1", "alpha beta gamma delta epsilon zeta eta", "crime", ["crime|x|gid_1|d"], "h1", "kaggle", "bn")])
    te = mk([("bdaily_en__h1", "completely different words appear in this one text ok", "crime", ["crime|x|gid_1|d"], "h1",
              "bdaily_en", "en")])
    parts = {"train": tr, "valid": te.iloc[0:0], "test": te}
    r = av.audit_view("relevance", parts)
    assert r["checks"]["incident_cluster_overlap"]["status"] == "FAIL"
    assert r["checks"]["cross_source_prefix_duplicates"]["status"] == "FAIL"
    assert r["checks"]["id_overlap"]["status"] == "PASS"


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_manifest_build_materialize_roundtrip_and_determinism(tmp_path):
    root = tmp_path / "src"
    df = _ner_df()
    for p in ("train", "valid", "test"):
        rows = df[df["orig_split"] == p].drop(columns=["orig_split"]).to_dict("records")
        _write_jsonl(root / "data/generic/processed" / f"ner_{p}.jsonl", rows)
    args = ["build", "--source-root", str(root), "--datasets", "ner", "--seed", "3"]
    m1, m2, priv1, priv2 = tmp_path / "m1", tmp_path / "m2", tmp_path / "p1", tmp_path / "p2"
    assert splits_main(args + ["--manifest-dir", str(m1), "--private-dir", str(priv1)]) == 0
    assert splits_main(args + ["--manifest-dir", str(m2), "--private-dir", str(priv2)]) == 0
    a, b = read_manifest(m1 / "ner_split_manifest.json"), read_manifest(m2 / "ner_split_manifest.json")
    assert a["partitions"] == b["partitions"] and a["materialized"] == b["materialized"]
    assert a["contains_text"] is False and "Sentence" not in (m1 / "ner_split_manifest.json").read_text()
    assert set(a["sources"]) == {"train", "valid", "test"} and all(len(v["sha256"]) == 64 for v in a["sources"].values())
    # different seed -> different split
    m3 = tmp_path / "m3"
    splits_main(["build", "--source-root", str(root), "--datasets", "ner", "--seed", "4",
                 "--manifest-dir", str(m3), "--private-dir", str(tmp_path / "p3")])
    assert read_manifest(m3 / "ner_split_manifest.json")["partitions"] != a["partitions"]
    # materialize from original files + manifest reproduces recorded hashes
    assert splits_main(["materialize", "--source-root", str(root), "--datasets", "ner",
                        "--manifest-dir", str(m1), "--private-dir", str(tmp_path / "re")]) == 0
    # tamper with a source -> hash mismatch detected
    (root / "data/generic/processed/ner_test.jsonl").write_text("", encoding="utf-8")
    assert splits_main(["materialize", "--source-root", str(root), "--datasets", "ner",
                        "--manifest-dir", str(m1), "--private-dir", str(tmp_path / "re2")]) != 0


def test_compact_manifest_dump_keeps_lists_on_one_line():
    text = dumps_manifest({"a": {"ids": [1, 2, 3]}, "b": "x"})
    assert "[1,2,3]" in text and json.loads(text)["a"]["ids"] == [1, 2, 3]
