"""Tests for ml.evaluation.bn_ner_gold. ALL DATA AND ALL 'ANNOTATIONS' ARE SYNTHETIC (random pseudo-Bengali strings and
scripted tag sequences). They test tooling only and are not annotations or results."""
from __future__ import annotations

import json
import random

import pandas as pd
import pytest

from ml.evaluation.bn_ner_gold import build_subset as BS
from ml.evaluation.bn_ner_gold import common as C
from ml.evaluation.bn_ner_gold import evaluate as EV
from ml.evaluation.bn_ner_gold import tools as T

CONS = list("কখগঘচছজঝটঠডঢতথদধনপফবভমযরলশষসহ")
VOW = ["া", "ি", "ু", "ে", "ো", ""]
WEAK = {"VEHICLE": ["বাস", "ট্রাক"], "CROP": ["ধান"]}
ARTS = ("bdnews24", "bdpratidin", "prothomalo")


def word(rng):
    return "".join(rng.choice(CONS) + rng.choice(VOW) for _ in range(rng.randint(2, 4)))


def sentence(rng, n, dict_word=None):
    ws = [word(rng) for _ in range(n)]
    if dict_word:
        ws[2] = dict_word
    return " ".join(ws) + " ।"


def make_articles(n_per_source=60, seed=3):
    rng = random.Random(seed)
    rows = []
    for s in ARTS:
        for i in range(n_per_source):
            sents = [sentence(rng, rng.randint(9, 20), "ট্রাকের" if (j == 0 and i % 2 == 0) else None) for j in range(4)]
            body = " ".join(sents)
            rows.append({"article_id": f"{s}__{i:04d}", "body": body, "source": s, "language": "bn", "word_count": len(body.split())})
    rows.append({"article_id": "en__1", "body": "A bus hit a truck in Dhaka on Monday morning today ok.", "source": "bdnews24", "language": "en", "word_count": 60})
    return pd.DataFrame(rows)


def test_tokenizer_regex_pinned_to_prepare_ner_dataset():
    src = open("ml/preprocessing/prepare_ner_dataset.py", encoding="utf-8").read()
    assert 'TOKEN_RE = re.compile(r"' + C.TOKEN_RE_PATTERN + '")' in src
    assert C.tokenize("ঢাকা-চট্টগ্রাম মহাসড়কে ৩৫টি।") == ["ঢাকা", "-", "চট্টগ্রাম", "মহাসড়কে", "৩৫টি", "।"]
    assert len(C.LABELS) == 23


def test_load_weak_dicts_from_real_source():
    w = BS.load_weak_dicts("ml/preprocessing/prepare_ner_dataset.py")
    assert set(w) == {"VEHICLE", "CROP", "DISASTER_TYPE", "CRIME_TYPE"}
    assert BS.has_dict_hit(["সাভারে", "ট্রাকের"], w) and not BS.has_dict_hit(["সাভারে"], w)


def run_build(**kw):
    arts = make_articles()
    excl = {"bdnews24__0000", "prothomalo__0003"}
    ner = [{"tokens": C.tokenize(arts.iloc[10]["body"].split(" ।")[0] + " ।"), "tags": [], "lang": "bn"}]
    return arts, excl, ner, BS.build(arts, excl, ner, WEAK, salt="SYN", per_cell=8, frame_articles_per_source=60, **kw)


def test_build_quotas_exclusions_blind_export_and_reproducible():
    arts, excl, ner, res = run_build(seed=5)
    rows, key = res["export_rows"], res["key"]
    assert len(rows) == 6 * 8 and all(v["shortfall"] == 0 for v in res["cell_stats"].values())
    assert res["exclusions"]["excluded_by_id"] == 2 and res["exclusions"]["excluded_by_id_suffix"] == 4 and res["exclusions"]["eligible_bn_articles"] == 180 - 2 - 4
    assert not {k["article_id"] for k in key} & excl
    assert len({k["article_id"] for k in key}) == len(key)       # one sentence per article
    assert all(8 <= len(r["tokens"]) <= 60 for r in rows)
    assert set(map(lambda r: r["dict_stratum"], key)) == {"dict_hit", "no_dict"}
    assert all(0 < k["approx_inclusion_prob"] <= 1 for k in key)
    for r in rows:   # blinded: no tags, ids opaque, no stratum/source/dictionary keys
        assert set(r) == {"sentence_id", "tokens", "tags", "annotator_id", "label_provenance", "notes"}
        assert set(r["tags"]) == {""} and r["annotator_id"] == "" and r["label_provenance"] == ""
        assert r["sentence_id"].startswith("S") and "__" not in r["sentence_id"]
    blob = json.dumps(rows, ensure_ascii=False)
    assert "bdnews24" not in blob and "dict_hit" not in blob
    assert [r["sentence_id"] for r in rows] == [r["sentence_id"] for r in BS.build(arts, excl, ner, WEAK, salt="SYN", per_cell=8, frame_articles_per_source=60, seed=5)["export_rows"]]


def test_near_duplicate_of_training_sentence_is_rejected():
    arts = make_articles()
    train_sents = []
    for b in arts["body"]:
        train_sents.append(C.tokenize(b.split(" ।")[0] + " ।"))   # EVERY article's first sentence is in the NER training data
    ner = [{"tokens": t, "tags": [], "lang": "bn"} for t in train_sents]
    res = BS.build(arts, set(), ner, WEAK, salt="S", per_cell=8, frame_articles_per_source=60, seed=1)
    firsts = {tuple(t) for t in train_sents}
    assert all(tuple(r["tokens"]) not in firsts for r in res["export_rows"])
    assert res["selection_rejections"].get("near_dup_of_ner_train_valid_test", 0) > 0


def test_shingle_index_threshold():
    idx = BS.ShingleIndex()
    a = [f"w{i}" for i in range(10)]
    idx.add(BS.hashed_shingles(a, 5))
    assert idx.near_dup(BS.hashed_shingles(a, 5), 0.8)
    assert not idx.near_dup(BS.hashed_shingles(a[:6] + ["x1", "x2", "x3", "x4"], 5), 0.8)


# ---- annotation-side tooling on SYNTHETIC annotations ---------------------------------------------------------
EXPORT = [{"sentence_id": f"S{i}", "tokens": ["ঢাকায়", "বাস", "উল্টে", "৩", "জন", "নিহত", "।"], "tags": [""] * 7, "annotator_id": "", "label_provenance": ""}
          for i in range(6)]


def ann(aid, tag_fn, prov="human_gold"):
    return [{"sentence_id": e["sentence_id"], "tokens": e["tokens"], "tags": tag_fn(i), "annotator_id": aid, "label_provenance": prov}
            for i, e in enumerate(EXPORT)]


BASE = ["B-LOCATION", "B-VEHICLE", "O", "B-NUMBER", "O", "O", "O"]


def test_validate_catches_problems():
    ok = T.validate(ann("a01", lambda i: BASE), EXPORT)
    assert ok["ok"]
    empty = T.validate(ann("a01", lambda i: [""] * 7), EXPORT)
    assert not empty["ok"] and "empty tag" in empty["errors"][0]
    bad_bio = T.validate(ann("a01", lambda i: ["I-LOCATION"] + BASE[1:]), EXPORT)
    assert any("does not continue" in e for e in bad_bio["errors"])
    assert any("unknown tag" in e for e in T.validate(ann("a01", lambda i: ["B-PER"] + BASE[1:]), EXPORT)["errors"])
    misaligned = ann("a01", lambda i: BASE)
    misaligned[0]["tokens"] = misaligned[0]["tokens"][:-1]
    assert any("token alignment" in e for e in T.validate(misaligned, EXPORT)["errors"])
    assert any("label_provenance" in e for e in T.validate(ann("a01", lambda i: BASE, prov="silver_llm"), EXPORT)["errors"])
    assert any("non-human" in e for e in T.validate(ann("gpt4", lambda i: BASE), EXPORT)["errors"])
    assert not T.validate(ann("a01", lambda i: BASE)[:3], EXPORT)["ok"]
    assert T.validate(ann("a01", lambda i: BASE)[:3], EXPORT, require_complete=False)["ok"]


def test_agreement_f1_and_kappa():
    a = ann("a01", lambda i: BASE)
    b = ann("a02", lambda i: BASE if i < 4 else ["B-LOCATION", "B-VEHICLE", "O", "O", "O", "O", "O"])
    r = T.agreement(a, b, B=50, seed=1)
    assert r["n_sentences"] == 6 and r["sentences_identical"] == 4
    assert abs(r["entity_f1_exact"] - (2 * 16 / (2 * 16 + 2))) < 1e-9   # tp=16, fp=0, fn=2
    assert 0 < r["token_kappa_bio23"] < 1 and r["token_kappa_type12"] >= r["token_kappa_bio23"] - 1e-9
    same = T.agreement(a, a, B=10, seed=1)
    assert same["entity_f1_exact"] == 1.0 and same["token_kappa_bio23"] == 1.0
    assert T.cohen_kappa(["a", "b"], ["b", "a"]) == -1.0


def test_finalize_requires_adjudication_and_independence():
    a = ann("a01", lambda i: BASE)
    b = ann("a02", lambda i: BASE if i != 2 else ["B-LOCATION"] + ["O"] * 6)
    with pytest.raises(ValueError, match="no adjudication"):
        T.finalize(a, b, EXPORT)
    adj = [{"sentence_id": "S2", "tokens": EXPORT[2]["tokens"], "tags": BASE, "adjudicator_id": "a03", "label_provenance": "human_gold"}]
    gold, s = T.finalize(a, b, EXPORT, adj)
    assert s == {"n_dropped_excluded": 0, "n_gold": 6, "agreement": 5, "adjudicated": 1}
    g2 = {r["sentence_id"]: r for r in gold}["S2"]
    assert g2["annotator_ids"] == ["a01", "a02", "a03"] and g2["label_provenance"] == "human_gold"
    with pytest.raises(ValueError, match="third person"):
        T.finalize(a, b, EXPORT, [{**adj[0], "adjudicator_id": "a01"}])
    with pytest.raises(ValueError, match="different people"):
        T.finalize(a, ann("a01", lambda i: BASE), EXPORT)


def _gold():
    a = ann("a01", lambda i: BASE)
    return T.finalize(a, ann("a02", lambda i: BASE), EXPORT)[0]


def test_evaluate_refuses_non_human_gold():
    gold = _gold()
    preds = [{"sentence_id": g["sentence_id"], "tags": g["tags"]} for g in gold]
    for bad in ("silver_llm", "weak_dictionary", "rule_derived", "public_benchmark", "", None):
        g = [{**x, "label_provenance": bad} for x in gold]
        with pytest.raises(EV.Refused, match="never scored as gold"):
            EV.evaluate(g, preds)
    with pytest.raises(EV.Refused, match=">=2 distinct"):
        EV.evaluate([{**x, "annotator_ids": ["a01"]} for x in gold], preds)
    with pytest.raises(EV.Refused, match="no prediction"):
        EV.evaluate(gold, preds[:2])
    with pytest.raises(EV.Refused, match="not token-aligned"):
        EV.evaluate(gold, [{"sentence_id": p["sentence_id"], "tags": p["tags"][:-1]} for p in preds])


def test_evaluate_scores_and_grouped_bootstrap():
    gold = _gold()
    key = [{"sentence_id": g["sentence_id"], "group_id": f"G{i // 2}", "source": "bdnews24" if i < 3 else "prothomalo"} for i, g in enumerate(gold)]
    perfect = [{"sentence_id": g["sentence_id"], "tags": g["tags"]} for g in gold]
    r = EV.evaluate(gold, perfect, key, B=50, seed=2)
    assert r["status"] == "COMPUTED_ON_HUMAN_GOLD" and r["micro"]["f1"] == 1.0 and r["n_bootstrap_groups"] == 3
    assert r["per_type"]["VEHICLE"]["support"] == 6 and set(r["per_source"]) == {"bdnews24", "prothomalo"}
    allO = [{"sentence_id": g["sentence_id"], "tags": ["O"] * 7} for g in gold]
    r0 = EV.evaluate(gold, allO, key, B=50, seed=2)
    assert r0["micro"]["f1"] == 0.0 and r0["micro"]["recall"] == 0.0
    half = [{"sentence_id": g["sentence_id"], "tags": g["tags"] if i % 2 else ["O"] * 7} for i, g in enumerate(gold)]
    rh = EV.evaluate(gold, half, key, B=200, seed=2)
    assert abs(rh["micro"]["f1"] - 2 / 3) < 1e-9 and rh["micro"]["f1_ci95"][0] <= rh["micro"]["f1"] <= rh["micro"]["f1_ci95"][1]


def test_cli_chain_synthetic(tmp_path):
    from ml.evaluation.bn_ner_gold.__main__ import main
    exp, a, b = tmp_path / "exp.jsonl", tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    C.write_jsonl(exp, EXPORT)
    C.write_jsonl(a, ann("a01", lambda i: BASE))
    C.write_jsonl(b, ann("a02", lambda i: BASE))
    C.write_conll(tmp_path / "exp.conll", EXPORT)
    assert C.read_conll(tmp_path / "exp.conll")[0]["tags"] == [""] * 7
    assert main(["validate", "--annotations", str(a), "--export", str(tmp_path / "exp.conll")]) == 0
    assert main(["agreement", "--a", str(a), "--b", str(b), "--bootstrap", "10", "--report", str(tmp_path / "ag.json")]) == 0
    assert main(["finalize", "--a", str(a), "--b", str(b), "--export", str(exp), "--out", str(tmp_path / "gold.jsonl")]) == 0
    C.write_jsonl(tmp_path / "pred.jsonl", [{"sentence_id": e["sentence_id"], "tags": BASE} for e in EXPORT])
    assert main(["evaluate", "--gold", str(tmp_path / "gold.jsonl"), "--predictions", str(tmp_path / "pred.jsonl"), "--bootstrap", "10",
                 "--report", str(tmp_path / "ev.json")]) == 0
    gold = C.read_jsonl(tmp_path / "gold.jsonl")
    C.write_jsonl(tmp_path / "silver.jsonl", [{**g, "label_provenance": "silver_llm"} for g in gold])
    assert main(["evaluate", "--gold", str(tmp_path / "silver.jsonl"), "--predictions", str(tmp_path / "pred.jsonl"), "--report", str(tmp_path / "x.json")]) == 1
    assert not (tmp_path / "x.json").exists()


def test_exclude_flow():
    a = ann("a01", lambda i: BASE)
    b = ann("a02", lambda i: BASE)
    for r in (a[0], b[0]):                       # both exclude S0 -> dropped, not an error
        r["tags"], r["notes"] = [""] * 7, "EXCLUDE: garbled"
    assert T.validate(a, EXPORT)["n_excluded_by_annotator"] == 1
    gold, s = T.finalize(a, b, EXPORT)
    assert s["n_gold"] == 5 and s["n_dropped_excluded"] == 1
    b[1]["tags"], b[1]["notes"] = [""] * 7, "EXCLUDE: truncated"      # only B excludes S1 -> needs adjudication
    with pytest.raises(ValueError, match="no adjudication"):
        T.finalize(a, b, EXPORT)
    assert T._disagreements(a, b) == ["S1"]
    assert T.agreement(a, b, B=5)["n_sentences"] == 4
    bad = ann("a01", lambda i: BASE)
    bad[0]["notes"] = "EXCLUDE: x"
    assert any("empty tags" in e for e in T.validate(bad, EXPORT)["errors"])
