"""Tests for the v0.3 retraining wrapper, span metrics, proxy experiment and run analysis.

SYNTHETIC fixtures only: they prove code behaviour (guards, metric arithmetic, alignment), not model quality.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.training._span_metrics import classification_report, f1_score, precision_score, recall_score, spans

TAGS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]


def test_spans_follow_bio_rules():
    assert spans(["B-PER", "I-PER", "O", "B-LOC"]) == {(0, 2, "PER"), (3, 4, "LOC")}
    assert spans(["I-PER", "I-PER"]) == {(0, 2, "PER")}  # lenient start, like conlleval
    assert spans(["B-PER", "I-LOC"]) == {(0, 1, "PER"), (1, 2, "LOC")}


def test_entity_f1_matches_hand_computation():
    gold = [["B-PER", "I-PER", "O", "B-LOC"], ["O", "B-LOC"]]
    pred = [["B-PER", "I-PER", "O", "B-PER"], ["O", "B-LOC"]]
    # tp=2 (PER span, 2nd-sentence LOC); fp=1 (wrong PER); fn=1 (first LOC)
    assert precision_score(gold, pred) == pytest.approx(2 / 3)
    assert recall_score(gold, pred) == pytest.approx(2 / 3)
    assert f1_score(gold, pred) == pytest.approx(2 / 3)
    rep = classification_report(gold, pred)
    assert rep["LOC"]["support"] == 2 and rep["PER"]["support"] == 1


def _write(p: Path, rows):
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _ner_dir(tmp_path, dup=False):
    rng = np.random.default_rng(0)
    words = ["রহিম", "ঢাকা", "Karim", "Savar", "ঘটনা", "bus", "crash", "রাজধানী"]
    def row(i):
        toks = [words[int(x)] for x in rng.integers(0, len(words), 5)]
        tags = ["O"] * 5
        if toks[0] in ("রহিম", "Karim"): tags[0] = "B-PER"
        if toks[2] in ("ঢাকা", "Savar"): tags[2] = "B-LOC"
        return {"tokens": toks, "tags": tags, "lang": "bn", "source": "synthetic"}
    d = tmp_path / "ner"; d.mkdir()
    rows = [row(i) for i in range(120)]
    _write(d / "ner_train.jsonl", rows[:80]); _write(d / "ner_valid.jsonl", rows[80:100]); _write(d / "ner_test.jsonl", rows[100:] if not dup else rows[:20])
    l2i = {t: i for i, t in enumerate(TAGS)}
    (d / "ner_label2id.json").write_text(json.dumps(l2i)); (d / "ner_id2label.json").write_text(json.dumps({str(v): k for k, v in l2i.items()}))
    return d, words


def test_proxy_ner_detects_duplicate_inflation(tmp_path):
    pytest.importorskip("sklearn")
    from ml.evaluation.proxy_leakage import run_ner
    d, _ = _ner_dir(tmp_path, dup=True)  # test = copies of training sentences
    res = run_ner(d, n_boot=20, seed=1)
    assert res["test_sentences_identical_to_train"] == 20 and res["test_sentences_identical_to_train_rate"] == 1.0
    assert "f1_ci95" not in res["test_all"] and len(res["test_all"]["ci95"]["f1"]) == 2


def test_proxy_re_reports_sentence_overlap(tmp_path):
    pytest.importorskip("sklearn")
    from ml.evaluation.proxy_leakage import run_re
    rels = ["NO_RELATION", "OCCURRED_IN", "HAS_DEATH_COUNT"]
    def mk(i, rel):
        return {"text": f"s{i % 12} word", "head_text": "a", "tail_text": "b", "head_type": "EVENT", "tail_type": "LOCATION", "relation": rel,
                "marked_text": f"[E1]a[/E1] s{i % 12} {rel.lower()} [E2]b[/E2]", "source": "synthetic"}
    d = tmp_path / "re"; d.mkdir()
    rows = [mk(i, rels[i % 3]) for i in range(90)]
    _write(d / "re_train.jsonl", rows[:60]); _write(d / "re_valid.jsonl", rows[60:75]); _write(d / "re_test.jsonl", rows[75:])
    (d / "re_label2id.json").write_text(json.dumps({r: i for i, r in enumerate(rels)}))
    res = run_re(d, n_boot=20, seed=1)
    assert res["n_test"] == 15 and 0.0 <= res["test_rows_sentence_in_train_rate"] <= 1.0
    assert res["test_all"]["accuracy"] > 0.9  # label is spelled in the text: trivially learnable


def test_analyze_ner_alignment_guard_and_ci(tmp_path):
    from ml.evaluation.analyze_retrain_v3 import analyze_ner, main
    preds = [{"row": 0, "gold": ["B-PER", "O"], "pred": ["B-PER", "O"]}, {"row": 1, "gold": ["B-LOC", "O"], "pred": ["O", "O"]}]
    test = [{"tokens": ["a", "b"], "lang": "bn", "source": "x"}, {"tokens": ["c", "d"], "lang": "en", "source": "y"}]
    out = analyze_ner(preds, test, np.array(["g1", "g2"]), 50, 3)
    assert out["overall"]["gold_entities"] == 2 and out["overall"]["f1"] == pytest.approx(2 * 1 * 0.5 / 1.5, abs=1e-3)
    assert {r["slice"] for r in out["by_language"]} == {"lang=bn", "lang=en"}
    run = tmp_path / "run"; run.mkdir(); _write(run / "test_predictions.jsonl", preds)
    tf = tmp_path / "t.jsonl"; _write(tf, test[:1])  # misaligned on purpose
    with pytest.raises(SystemExit):
        main(["--task", "ner", "--run", str(run), "--test-file", str(tf), "--out", str(tmp_path / "o.json")])


def test_analyze_re_macro_uses_supported_classes_only():
    from ml.evaluation.analyze_retrain_v3 import analyze_re
    preds = [{"gold": "A", "pred": "A"}, {"gold": "A", "pred": "B"}, {"gold": "B", "pred": "B"}, {"gold": "A", "pred": "C"}]
    out = analyze_re(preds, [{"source": "s"}] * 4, np.arange(4).astype(str), 20, 0)
    assert out["overall"]["accuracy"] == pytest.approx(0.5)
    # class C is predicted but has no support: excluded from the supported-class macro
    f_a = 2 * 1 / (2 * 1 + 0 + 2); f_b = 2 * 1 / (2 * 1 + 1 + 0)
    assert out["overall"]["macro_f1_supported_classes"] == pytest.approx((f_a + f_b) / 2, abs=1e-3)
    assert any(r["low_support(<10)"] for r in out["per_relation"])


def _toy_tokenizer(tmp_path, words):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3, "[E1]": 4, "[/E1]": 5, "[E2]": 6, "[/E2]": 7}
    for w in words: vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    d = tmp_path / "tok"; d.mkdir(); tok.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "pad_token": "<pad>", "bos_token": "<s>", "eos_token": "</s>"}))
    return d


def test_retrain_v3_guards_and_smoke(tmp_path):
    pytest.importorskip("torch"); pytest.importorskip("transformers"); pytest.importorskip("datasets"); pytest.importorskip("accelerate")
    from ml.training import retrain_v3
    d, words = _ner_dir(tmp_path)
    tok = _toy_tokenizer(tmp_path, words)
    out = tmp_path / "run"
    rc = retrain_v3.main(["--task", "ner", "--splits", str(d), "--out", str(out), "--tiny", "--tokenizer-dir", str(tok), "--epochs", "1", "--batch-size", "8", "--max-length", "16"])
    assert rc == 0
    for f in ("frozen_config.json", "frozen_config.sha256", "metrics.json", "run_environment.json", "test_predictions.jsonl", "TEST_LOCK", "training_log_history.json"):
        assert (out / f).exists(), f
    env = json.loads((out / "run_environment.json").read_text())
    assert env["tiny_smoke"] is True and env["epochs_completed"] == 1.0 and "torch" in env["versions"]
    preds = [json.loads(l) for l in open(out / "test_predictions.jsonl")]
    assert len(preds) == 20 and set(preds[0]) == {"row", "gold", "pred"}  # labels only: no text leaves the run
    with pytest.raises(SystemExit):  # never overwrite an existing run
        retrain_v3.main(["--task", "ner", "--splits", str(d), "--out", str(out), "--tiny", "--tokenizer-dir", str(tok)])
    cfg = json.loads((out / "frozen_config.json").read_text())
    assert cfg["selection_split"] == "valid" and cfg["test_evaluations_allowed"] == 1 and cfg["seed"] == 13
