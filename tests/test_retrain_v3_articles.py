"""Tests for the article-level retraining kit (relevance / event_type / evidence) and its analysis.

SYNTHETIC fixtures + a randomly initialised tiny XLM-R: they prove code behaviour (guards, threshold rules, sampler weights, output
hygiene), NOT model quality. Every smoke run is SMOKE_ONLY.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from ml.training import retrain_v3_articles as R

SENT = "SENTINELTEXT"  # present in every synthetic text: must never appear in any output outside model/ and checkpoints/
WORDS = ["crash", "killed", "flood", "arrest", "police", "market", "budget", "rain", "river", "bus", "truck", "village", "minister", "stock", "dhaka", "savar"]


def _write(p: Path, rows):
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _tok(tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3}
    for w in WORDS + [SENT, "type:", "target:", "need:", "event:", "|", "death_count", "ATTRIBUTE", "EVENT"]:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    d = tmp_path / "tok"; d.mkdir(); tok.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "pad_token": "<pad>", "bos_token": "<s>",
                                                          "eos_token": "</s>", "model_input_names": ["input_ids", "attention_mask"]}))
    return d


def _article_rows(n, seed, flip=False, multi=False):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        kind = rng.choice(["none", "accident", "disaster", "crime"])
        base = {"none": ["market", "budget", "stock", "minister"], "accident": ["crash", "bus", "truck", "killed"], "disaster": ["flood", "rain", "river", "village"],
                "crime": ["arrest", "police", "dhaka", "savar"]}[kind]
        text = f"{SENT} " + " ".join(rng.choices(base, k=5))
        flags = {f"has_{k}": int(kind == k) for k in ("accident", "disaster", "crime")}
        rel = int(kind != "none")
        if flip:
            rel = 1 - rel; flags = {k: 1 - v for k, v in flags.items()} if rel else {k: 0 for k in flags}
        rows.append({"article_id": f"a{seed}_{i}", "text": text, "relevant": rel, **flags, "has_crop_report": 0, "combo": kind, "language": "bn" if i % 3 else "en",
                     "source": "s1" if i % 2 else "s2"})
    return rows


def _article_dir(tmp_path, name, flip_test=False):
    d = tmp_path / name; d.mkdir()
    _write(d / "train.jsonl", _article_rows(120, 1)); _write(d / "valid.jsonl", _article_rows(60, 2)); _write(d / "test.jsonl", _article_rows(40, 3, flip=flip_test))
    return d


def _evidence_rows(n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        doc = f"d{seed}_{i // 4}"
        lab = int(rng.random() < 0.4)
        words = rng.choices(WORDS, k=4)
        if lab:
            words[0] = "killed"
        src = "news" if i % 5 else "bn"
        rows.append({"document_id": doc, "target_type": "ATTRIBUTE", "target": "death_count", "target_description": "need", "event_type": "EVENT", "sentence": f"{SENT} " + " ".join(words),
                     "sentence_index": i % 4, "label": lab, "language": "bn" if src == "bn" else "en", "source": src})
    return rows


def _evidence_dir(tmp_path):
    d = tmp_path / "evidence"; d.mkdir()
    _write(d / "train.jsonl", _evidence_rows(160, 1)); _write(d / "valid.jsonl", _evidence_rows(48, 2)); _write(d / "test.jsonl", _evidence_rows(48, 3))
    return d


def _run(task, d, out, tok, extra=()):
    return R.main(["--task", task, "--splits", str(d), "--out", str(out), "--tiny", "--tokenizer-dir", str(tok), "--epochs", "1", "--batch-size", "8",
                   "--max-length", "24", "--num-workers", "0", *extra])


# ───────── pure-logic tests (hand-computed) ─────────
def test_recall_floor_threshold_hand_example():
    y = [1, 1, 1, 1, 0, 0]; p = [0.9, 0.8, 0.7, 0.4, 0.6, 0.2]
    t = R.select_recall_floor_threshold(y, p, 0.75)  # recall >= 0.75 needs 3 of 4 positives => highest such threshold is 0.7
    assert t["threshold"] == pytest.approx(0.7) and t["floor_reachable"] and t["validation_recall_at_threshold"] == pytest.approx(0.75)
    assert t["validation_precision_at_threshold"] == pytest.approx(1.0)
    t = R.select_recall_floor_threshold(y, p, 0.97)  # all 4 positives needed => 0.4 (the 0.6 negative slips in: precision 4/5)
    assert t["threshold"] == pytest.approx(0.4) and t["validation_precision_at_threshold"] == pytest.approx(0.8)
    t = R.select_recall_floor_threshold(y, p, 1.01)  # unreachable => 0.5 fallback
    assert t["threshold"] == 0.5 and t["floor_reachable"] is False


def test_label_thresholds_hand_example_and_multilabel_decision():
    y = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 1]])
    prob = np.array([[0.36, 0.11, 0.91], [0.36, 0.11, 0.21], [0.21, 0.81, 0.21], [0.21, 0.81, 0.91]])
    sel = R.select_label_thresholds(y, prob)["thresholds"]
    # perfect F1 for any t in (neg, pos]; the grid linspace(0.1,0.9,33) (step 0.025) first reaches it at 0.225 / 0.125 / 0.225; first best wins
    assert sel == {"accident": 0.225, "disaster": 0.125, "crime": 0.225}
    tvec = np.array([sel[l] for l in R.EVENT_LABELS])
    fired = (prob >= tvec).astype(int)
    assert fired.tolist() == y.tolist()  # per-label thresholds reproduce the labels; several labels can fire at once (row 4: disaster + crime)


def test_weights_and_source_balancing():
    assert R.class_weights([0, 0, 0, 1]) == pytest.approx([4 / 6, 4 / 2])
    y = np.array([[1, 1, 0]] + [[0, 1, 0]] * 99)
    # label 0: neg/pos = 99/1 -> capped 10; label 1: 1.0 (pos 100 of 100 -> neg 0 / pos 100 = 0); label 2: no positives -> 100/1 -> capped 10
    assert R.pos_weights(y, cap=10.0).tolist() == [10.0, 0.0, 10.0]
    assert R.pos_weights(np.array([[1], [0], [0]]), cap=10.0).tolist() == [2.0]
    src = ["a"] * 8 + ["b"] * 2
    w = R.source_sample_weights(src)
    assert w[0] == pytest.approx(1 / 8) and w[-1] == pytest.approx(1 / 2)
    mass = {s: sum(x for x, t in zip(w, src) if t == s) for s in set(src)}
    assert mass["a"] == pytest.approx(mass["b"])  # equal expected mass per source => minority source oversampled 4x per row
    import torch
    draw = list(torch.utils.data.WeightedRandomSampler(w, 4000, replacement=True, generator=torch.Generator().manual_seed(0)))
    share_b = sum(1 for i in draw if src[i] == "b") / 4000
    assert 0.45 < share_b < 0.55


def test_ranking_by_unit_hand_example():
    keys = ["u1"] * 4 + ["u2"] * 2 + ["u3"] * 3
    probs = [0.9, 0.8, 0.7, 0.1, 0.5, 0.4, 0.9, 0.8, 0.7]
    labels = [0, 1, 1, 0, 0, 1, 0, 0, 0]  # u3 has no positive => not a valid unit
    per = R.ranking_by_unit(keys, probs, labels)
    assert set(per) == {"u1", "u2"}
    # u1 ranked labels = [0,1,1,0]: recall@1 = 0, recall@3 = 2/min(2,3), mrr = 1/2
    assert per["u1"]["recall@1"] == 0.0 and per["u1"]["recall@3"] == pytest.approx(1.0) and per["u1"]["mrr"] == pytest.approx(0.5)
    assert per["u2"]["recall@1"] == 0.0 and per["u2"]["mrr"] == pytest.approx(0.5)
    m = R.mean_ranking(per)
    assert m["n_units"] == 2 and m["mrr"] == pytest.approx(0.5)


def test_prepare_rows_drops_crop_only_and_keeps_row_index():
    rows = [{"article_id": "a", "text": "t", "relevant": 0, "has_accident": 0, "has_disaster": 0, "has_crime": 0, "has_crop_report": 0, "language": "en", "source": "s"},
            {"article_id": "b", "text": "t", "relevant": 1, "has_accident": 0, "has_disaster": 0, "has_crime": 0, "has_crop_report": 1, "language": "en", "source": "s"},
            {"article_id": "c", "text": "t", "relevant": 1, "has_accident": 1, "has_disaster": 0, "has_crime": 0, "has_crop_report": 0, "language": "en", "source": "s"}]
    keep, src, dropped = R.prepare_rows("event_type", rows)
    assert dropped == 1 and src == [0, 2] and len(keep) == 2
    assert R.prepare_rows("relevance", rows)[2] == 0
    with pytest.raises(SystemExit):
        R.prepare_rows("evidence", rows)  # wrong schema is refused


def test_test_lock_is_atomic(tmp_path):
    R.acquire_test_lock(tmp_path)
    with pytest.raises(SystemExit):
        R.acquire_test_lock(tmp_path)


# ───────── end-to-end smoke (tiny random model; SMOKE_ONLY) ─────────
def _heavy():
    for m in ("torch", "transformers", "accelerate", "sklearn"):
        pytest.importorskip(m)


def _no_text(out: Path):
    for f in out.rglob("*"):
        if f.is_file() and "model" not in f.relative_to(out).parts[:1] and "checkpoints" not in f.relative_to(out).parts[:1]:
            assert SENT not in f.read_text(errors="ignore"), f"article text leaked into {f}"


@pytest.mark.parametrize("task", ["relevance", "event_type"])
def test_article_smoke_guards_outputs_and_no_text(tmp_path, task):
    _heavy()
    tok = _tok(tmp_path); d = _article_dir(tmp_path, "art"); out = tmp_path / "run"
    assert _run(task, d, out, tok) == 0
    for f in ("frozen_config.json", "frozen_config.sha256", "thresholds.json", "validation_predictions.jsonl", "test_predictions.jsonl", "TEST_LOCK", "metrics.json",
              "run_environment.json", "model_manifest.json", "training_log_history.json"):
        assert (out / f).exists(), f
    cfg = json.loads((out / "frozen_config.json").read_text())
    assert cfg["selection_split"] == "valid" and cfg["threshold_selection_split"] == "valid" and cfg["test_evaluations_allowed"] == 1 and cfg["seed"] == 13
    import hashlib
    assert hashlib.sha256((out / "frozen_config.json").read_text().rstrip("\n").encode()).hexdigest() == (out / "frozen_config.sha256").read_text().strip()
    assert set(cfg["inputs_sha256"]) == {"train.jsonl", "valid.jsonl", "test.jsonl"}
    env = json.loads((out / "run_environment.json").read_text())
    assert env["status"] == "SMOKE_ONLY" and "torch" in env["versions"] and "cuda_available" in env["hardware"] and env["checkpoint_sha256"]
    man = json.loads((out / "model_manifest.json").read_text())
    assert man["status"] == "SMOKE_ONLY" and man["max_length"] == 24 and man["labels"]
    assert json.loads((out / "thresholds.json").read_text())["test_used"] is False
    preds = [json.loads(l) for l in open(out / "test_predictions.jsonl")]
    assert [p["row"] for p in preds] == list(range(40))  # deterministic order = test file order
    assert set(preds[0]) == {"row", "gold", "prob", "pred"}
    _no_text(out)
    with pytest.raises(SystemExit):  # never overwrite an existing run
        _run(task, d, out, tok)
    with pytest.raises(SystemExit):  # a pre-existing lock refuses a second test evaluation
        out2 = tmp_path / "run2"; out2.mkdir()
        R.acquire_test_lock(out2); R.acquire_test_lock(out2)


@pytest.mark.parametrize("task", ["relevance", "event_type"])
def test_thresholds_use_validation_only_adversarial_test(tmp_path, task):
    """Same train/valid, test labels inverted: thresholds and validation predictions must be IDENTICAL, and thresholds must be
    exactly reproducible from the saved VALIDATION predictions alone."""
    _heavy()
    tok = _tok(tmp_path); d1 = _article_dir(tmp_path, "a1"); d2 = _article_dir(tmp_path, "a2", flip_test=True)
    o1, o2 = tmp_path / "r1", tmp_path / "r2"
    _run(task, d1, o1, tok); _run(task, d2, o2, tok)
    t1, t2 = (json.loads((o / "thresholds.json").read_text()) for o in (o1, o2))
    assert t1 == t2
    v1 = [json.loads(l) for l in open(o1 / "validation_predictions.jsonl")]
    assert v1 == [json.loads(l) for l in open(o2 / "validation_predictions.jsonl")]
    m1, m2 = (json.loads((o / "metrics.json").read_text())["test"] for o in (o1, o2))
    assert m1 != m2  # the test labels did change the test metrics, but nothing upstream of them
    gold = np.array([r["gold"] for r in v1]); prob = np.array([r["prob"] for r in v1])
    if task == "relevance":
        assert R.select_recall_floor_threshold(gold, prob, 0.97)["threshold"] == pytest.approx(t1["relevance"]["threshold"], abs=1e-6)
    else:
        assert R.select_label_thresholds(gold, prob)["thresholds"] == t1["thresholds"]


def test_evidence_smoke_source_balancing_ranking_and_analysis(tmp_path):
    _heavy()
    tok = _tok(tmp_path); d = _evidence_dir(tmp_path); out = tmp_path / "ev"
    assert _run("evidence", d, out, tok) == 0
    cfg = json.loads((out / "frozen_config.json").read_text())
    assert cfg["balance_sources"] is True and cfg["early_stopping_patience"] == 2 and cfg["max_length"] == 24
    m = json.loads((out / "metrics.json").read_text())
    assert m["status"] == "SMOKE_ONLY" and set(m["test"]["per_source"]) == {"news", "bn"}
    assert m["runtime_weights"]["source_counts"] == {"news": 128, "bn": 32}
    assert m["test"]["ranking"]["n_units"] > 0
    assert json.loads((out / "thresholds.json").read_text())["threshold"] == 0.5
    _no_text(out)
    from ml.evaluation.analyze_retrain_articles import main as analyze_main
    res_path = tmp_path / "an.json"
    assert analyze_main(["--task", "evidence", "--run", str(out), "--test-file", str(d / "test.jsonl"), "--out", str(res_path), "--csv", str(tmp_path / "t.csv"), "--bootstrap", "30"]) == 0
    res = json.loads(res_path.read_text())
    assert res["run_status"] == "SMOKE_ONLY" and res["bootstrap_resamples"] == 30 and res["group_column"] == "document_id"
    sl = {(r["slice_type"], r["slice"]): r for r in res["tables"]["binary_by_slice"]}
    assert sl[("ALL", "ALL")]["n"] == 48 and ("source", "bn") in sl and "ci95" in sl[("ALL", "ALL")]["metrics"]["f1"]
    assert "ranking_by_slice" in res["tables"] and (tmp_path / "t.csv").read_text().startswith("table,")


def test_analysis_relevance_and_event_type_and_misalignment(tmp_path):
    _heavy()
    from ml.evaluation.analyze_retrain_articles import analyze, main as analyze_main
    tok = _tok(tmp_path); d = _article_dir(tmp_path, "art")
    for task in ("relevance", "event_type"):
        out = tmp_path / f"run_{task}"
        _run(task, d, out, tok)
        res = analyze(task, [json.loads(l) for l in open(out / "test_predictions.jsonl")], [json.loads(l) for l in open(d / "test.jsonl")], 20, 13)
        assert res["group_column"] == "article_id" and res["tables"]
        first = next(iter(res["tables"].values()))[0]
        assert first["slice"] == "ALL" and first["n"] == 40
        if task == "event_type":
            lab = {(r["label"], r["slice"]): r for r in res["tables"]["per_label_by_slice"]}
            assert lab[("accident", "ALL")]["support"] == sum(json.loads(l)["has_accident"] for l in open(d / "test.jsonl"))
    short = tmp_path / "short.jsonl"; short.write_text(open(d / "test.jsonl").readlines()[0])
    with pytest.raises(SystemExit):
        analyze_main(["--task", "relevance", "--run", str(tmp_path / "run_relevance"), "--test-file", str(short), "--out", str(tmp_path / "x.json")])
