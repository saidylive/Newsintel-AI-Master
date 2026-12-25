"""Gold-300 export blinding + offset validation (SYNTHETIC data, incl. Bengali combining chars)."""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path

import pytest

from ml.evaluation.gold300 import common, export, sampling, validate
from ml.evaluation.gold300.common import write_jsonl
from tests.gold300_synth import synth_pool

REPO = Path(__file__).resolve().parents[1]


def _selection(tmp_path):
    pools = synth_pool(n_per_cell=12)
    a, r = tmp_path / "a.jsonl", tmp_path / "r.jsonl"
    write_jsonl(a, pools["rule_accepted"])
    write_jsonl(r, pools["rule_rejected"])
    q = {"pilot": {s: {"rule_accepted": 2, "rule_rejected": 2} for s in common.STRATA}, "test": {}}
    rows, _ = sampling.sample([str(a)], [str(r)], sampling.SampleParams(seed=1), q)
    p = tmp_path / "sel.jsonl"
    write_jsonl(p, rows)
    return p, rows


def test_annotator_export_is_blinded(tmp_path):
    sel, rows = _selection(tmp_path)
    out, key = tmp_path / "pub", tmp_path / "priv" / "key.json"
    info = export.write_export(str(sel), "pilot", str(out), str(key), seed=1)
    assert info["n"] == 20
    blob = ""
    for f in out.iterdir():
        blob += f.read_text(encoding="utf-8")
    for r in map(json.loads, (out / "annotator_pilot.jsonl").read_text(encoding="utf-8").splitlines()):
        assert set(r) <= common.ANNOTATOR_EXPORT_KEYS
        assert r["article_id"].startswith("g300-")
        assert not any(k in r for k in ("stratum", "pool", "silver", "group_id", "split"))
    for orig in (x["article_id"] for x in rows):
        assert orig not in blob  # original ids (which here encode pool+stratum) never leak
    for forbidden in ('"stratum"', '"pool"', "rule_accepted", "rule_rejected", "silver", "candidate_stratum"):
        assert forbidden not in blob
    k = json.loads(key.read_text(encoding="utf-8"))
    assert len(k["articles"]) == 20
    assert {"stratum", "pool", "silver"} <= set(next(iter(k["articles"].values())))


def test_key_inside_export_dir_refused(tmp_path):
    sel, _ = _selection(tmp_path)
    with pytest.raises(ValueError):
        export.write_export(str(sel), "pilot", str(tmp_path / "pub"), str(tmp_path / "pub" / "k.json"), 1)


def test_assert_blinded_catches_leak():
    row = {"article_id": "x", "title": "", "body": "b", "language": "en", "stratum": "crime"}
    with pytest.raises(AssertionError):
        export.assert_blinded([row])


def test_constants_match_repo_schemas():
    def tup(path: str, name: str):
        tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == name:
                return ast.literal_eval(n.value)
    assert tup("ml/models/named_entity_recognition/schema.py", "ENTITY_TYPES") == common.ENTITY_TYPES
    assert tup("ml/models/relation_extraction/schema.py", "RELATIONS") == common.RELATIONS


# Bengali: "ক্ষ" = ক + virama + ষ ; "কি" = ক + ি
BODY = "ঢাকায় সড়ক দুর্ঘটনায় ক্ষতি হয়েছে। দুজন নিহত।"
ARTICLE = {"article_id": "g300-x", "title": "", "body": BODY, "language": "bn"}


def _ann(**kw):
    base = {"article_id": "g300-x", "annotator_id": "a01", "event_present": True,
            "event_types": ["accident"], "location": "ঢাকা", "event_date": None,
            "counts": {"death_count": 2, "injury_count": None, "affected_count": None},
            "evidence_spans": [], "entities": [], "relations": []}
    base.update(kw)
    return base


def _span(text, label="accident", key="event_type"):
    s = BODY.index(text)
    return {"start": s, "end": s + len(text), "text": text, key: label}


def codes(issues, sev="error"):
    return {i.code for i in issues if i.severity == sev}


def test_valid_offsets_pass():
    a = _ann(evidence_spans=[_span("দুজন নিহত।")], entities=[_span("ঢাকায়", "LOCATION", "type")])
    assert codes(validate.validate_annotation(a, ARTICLE)) == set()


def test_offset_text_mismatch_and_range():
    s = _span("দুজন নিহত।")
    s["start"] += 1  # text no longer equals body[start:end]
    assert "span_text_mismatch" in codes(validate.validate_annotation(_ann(evidence_spans=[s]), ARTICLE))
    far = {"start": 0, "end": len(BODY) + 5, "text": BODY, "event_type": "accident"}
    assert "span_out_of_range" in codes(validate.validate_annotation(_ann(evidence_spans=[far]), ARTICLE))


def test_no_normalization_applied_to_span_text():
    decomposed = "ড" + "\u09bc"  # ড + nukta (decomposed) vs precomposed ড় U+09DC
    body = "খবর " + "\u09dc" + "াকা"
    art = {**ARTICLE, "body": body}
    s = {"start": 4, "end": 5, "text": decomposed, "event_type": "accident"}  # NFC-equal, not identical
    iss = validate.validate_annotation(_ann(evidence_spans=[s]), art)
    assert "span_text_mismatch" in codes(iss)


def test_combining_boundary_warnings():
    i = BODY.index("ক্ষ")
    cut_mid_conjunct = {"start": i, "end": i + 2, "text": BODY[i:i + 2], "event_type": "accident"}
    w = codes(validate.validate_annotation(_ann(evidence_spans=[cut_mid_conjunct]), ARTICLE), "warning")
    assert "end_after_virama" in w
    j = BODY.index("ি") if "ি" in BODY else BODY.index("া")
    start_on_sign = {"start": j, "end": j + 3, "text": BODY[j:j + 3], "event_type": "accident"}
    w2 = codes(validate.validate_annotation(_ann(evidence_spans=[start_on_sign]), ARTICLE), "warning")
    assert "start_inside_cluster" in w2


def test_completeness_and_schema_checks():
    c = lambda **kw: codes(validate.validate_annotation(_ann(**kw), ARTICLE))  # noqa: E731
    assert "event_present_missing" in c(event_present=None)
    assert "event_without_type" in c(event_types=[])
    assert "type_without_event" in c(event_present=False)
    assert "bad_event_types" in c(event_types=["fire"])
    assert "bad_date_format" in c(event_date="12/05/2026")
    assert "bad_count_value" in c(counts={"death_count": -1})
    assert "bad_relation_index" in c(relations=[{"head": 0, "tail": 1, "relation": "OCCURRED_IN"}])
    assert "suspicious_annotator_id" in c(annotator_id="llm-teacher")
    assert "unknown_article_id" in codes(validate.validate_annotation(_ann(), None))


def test_per_annotator_report(tmp_path):
    exp = tmp_path / "e.jsonl"
    write_jsonl(exp, [ARTICLE, {**ARTICLE, "article_id": "g300-y"}])
    anns = tmp_path / "a.jsonl"
    write_jsonl(anns, [_ann(), _ann(article_id="g300-y", event_present=None)])
    rep = validate.validate_file(str(anns), str(exp))
    assert rep["annotators"]["a01"]["annotated"] == 2
    assert rep["annotators"]["a01"]["errors"] == {"event_present_missing": 1}
    assert rep["n_errors"] == 1
