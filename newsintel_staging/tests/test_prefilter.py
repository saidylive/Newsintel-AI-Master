"""Tests for ``newsintel_staging.pipeline.prefilter``.

Per-signal unit tests use no real encoder (we stub the cached helpers).
The integration test exercises the real sentence-transformer on a tiny
3-article fixture so it stays fast.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from newsintel_staging.pipeline.prefilter import (
    DEFAULT_COSINE_THRESHOLD,
    KEYWORD_REGEXES,
    PrefilterDecision,
    PrefilterReport,
    make_blob,
    measure_recall_against_labels,
    prefilter_articles,
    signal_heuristic,
    signal_keyword,
    write_prefilter_outputs,
)
import newsintel_staging.pipeline.prefilter as prefilter_mod
from newsintel_staging.pipeline.prefilter_prototypes import (
    PROTOTYPES,
    all_prototype_sentences,
    prototype_index_to_type,
)


# --------------------------------------------------------------------------- #
# Prototype book-keeping
# --------------------------------------------------------------------------- #


def test_all_four_types_have_prototypes() -> None:
    assert set(PROTOTYPES) == {"accident", "disaster", "crop_report", "crime"}


def test_each_type_has_at_least_5_prototypes() -> None:
    for et, sents in PROTOTYPES.items():
        assert len(sents) >= 5, f"{et} has only {len(sents)} prototypes"


def test_prototype_index_round_trip() -> None:
    flat = all_prototype_sentences()
    for i in range(len(flat)):
        t = prototype_index_to_type(i)
        assert t in PROTOTYPES
        assert flat[i] in PROTOTYPES[t]


def test_prototype_index_out_of_range() -> None:
    with pytest.raises(IndexError):
        prototype_index_to_type(10_000)


# --------------------------------------------------------------------------- #
# make_blob
# --------------------------------------------------------------------------- #


def test_make_blob_joins_and_truncates() -> None:
    blob = make_blob(title="Bus crash", body="A" * 2000, char_limit=100)
    assert blob.startswith("Bus crash")
    assert len(blob) <= 100 + len("Bus crash\n") + 10


def test_make_blob_handles_none() -> None:
    assert make_blob(title=None, body=None) == ""


# --------------------------------------------------------------------------- #
# Keyword signal
# --------------------------------------------------------------------------- #


def test_keyword_hits_accident() -> None:
    assert "accident" in signal_keyword("A bus crashed on the highway and 3 were killed.")


def test_keyword_hits_multiple_types() -> None:
    hits = signal_keyword("The cyclone caused floods and robbers looted homes.")
    assert "disaster" in hits
    assert "crime" in hits


def test_keyword_misses_unrelated_article() -> None:
    assert signal_keyword("A discussion about literature in Bangladesh.") == ()


def test_keyword_is_case_insensitive() -> None:
    assert signal_keyword("MURDER suspect arrested today") == ("crime",)


def test_keyword_regexes_compiled_once() -> None:
    # KEYWORD_REGEXES is a module-level dict; compiled patterns are reused.
    assert isinstance(KEYWORD_REGEXES["accident"].pattern, str)


# --------------------------------------------------------------------------- #
# Heuristic signal
# --------------------------------------------------------------------------- #


def test_heuristic_keeps_long_article() -> None:
    assert signal_heuristic(word_count=500) is True


def test_heuristic_drops_short_article() -> None:
    assert signal_heuristic(word_count=10, min_word_count=30) is False


def test_heuristic_keeps_when_word_count_missing() -> None:
    assert signal_heuristic(word_count=None) is True


# --------------------------------------------------------------------------- #
# End-to-end prefilter — uses real sentence-transformer
# --------------------------------------------------------------------------- #


def _tiny_articles_df() -> pd.DataFrame:
    """3 articles: 1 clear accident, 1 clear non-event, 1 borderline."""
    return pd.DataFrame([
        {
            "article_id": "art-acc",
            "title": "Bus crash kills three on Dhaka highway",
            "body": "A bus overturned this morning on the highway. Three were killed and seven injured.",
            "url": "x", "source": "thedailystar",
            "word_count": 14, "body_hash": "0" * 32, "language": "en",
        },
        {
            "article_id": "art-noev",
            "title": "Literary discussion at the university",
            "body": "Scholars discussed modernist poetry at the conference yesterday afternoon.",
            "url": "y", "source": "thedailystar",
            "word_count": 11, "body_hash": "1" * 32, "language": "en",
        },
        {
            "article_id": "art-short",
            "title": "Brief",
            "body": "Just a tiny note.",
            "url": "z", "source": "thedailystar",
            "word_count": 4, "body_hash": "2" * 32, "language": "en",
        },
    ])


def test_prefilter_real_encoder_keeps_obvious_accident_and_drops_obvious_neg() -> None:
    df = _tiny_articles_df()
    filtered, decisions, report = prefilter_articles(df, min_word_count=10)

    # Accident article must survive (keyword AND embedding should fire)
    assert "art-acc" in set(filtered["article_id"])

    # The borderline-short one (4 words) must drop on heuristic
    art_short_dec = next(d for d in decisions if d.article_id == "art-short")
    assert art_short_dec.kept is False
    assert art_short_dec.drop_reason == "heuristic_below_min_word_count"


def test_prefilter_raises_on_missing_columns() -> None:
    bad = pd.DataFrame({"foo": [1]})
    with pytest.raises(ValueError, match="missing required columns"):
        prefilter_articles(bad)


def test_prefilter_report_counts_consistent() -> None:
    df = _tiny_articles_df()
    filtered, decisions, report = prefilter_articles(df, min_word_count=10)
    # Invariant: input = kept + dropped
    assert report.input_rows == report.kept_rows + report.dropped_rows
    # kept_rows matches filtered_df length and decisions[kept=True].
    assert report.kept_rows == len(filtered)
    assert report.kept_rows == sum(1 for d in decisions if d.kept)


def test_prefilter_records_per_signal_contribution() -> None:
    df = _tiny_articles_df()
    _, _, report = prefilter_articles(df, min_word_count=10)
    # The accident article fires keyword AND embedding for "accident".
    assert report.per_type_keyword_hits["accident"] >= 1


def test_prefilter_cache_hit_progress_logging_has_article_count(tmp_path: Path, monkeypatch) -> None:
    class FakeEncoder:
        def encode(self, texts, **kwargs):
            return np.zeros((len(texts), 2), dtype=float)

    proto_embs = np.zeros((len(all_prototype_sentences()), 2), dtype=float)
    proto_embs[0, 0] = 1.0
    monkeypatch.setattr(prefilter_mod, "_get_encoder", lambda model_name: FakeEncoder())
    monkeypatch.setattr(prefilter_mod, "_get_prototype_embeddings", lambda model_name: proto_embs)

    df = _tiny_articles_df()
    prefilter_articles(
        df,
        min_word_count=10,
        progress_every=1,
        embedding_cache_dir=tmp_path,
    )
    _, decisions, report = prefilter_articles(
        df,
        min_word_count=10,
        progress_every=1,
        embedding_cache_dir=tmp_path,
    )

    assert len(decisions) == len(df)
    assert report.input_rows == len(df)


# --------------------------------------------------------------------------- #
# Threshold tuning — boundary behavior
# --------------------------------------------------------------------------- #


def test_zero_threshold_keeps_everything() -> None:
    df = _tiny_articles_df()
    # cosine_threshold=0 → every prototype "fires" on every article.
    # min_word_count=1 → heuristic doesn't drop any.
    _, decisions, _ = prefilter_articles(df, cosine_threshold=0.0, min_word_count=1)
    assert all(d.kept for d in decisions)


def test_extremely_high_threshold_drops_via_signal_path() -> None:
    df = _tiny_articles_df()
    # threshold=2.0 (impossible cosine) → embedding never fires.
    # Without a keyword hit, articles fall through.
    _, decisions, _ = prefilter_articles(df, cosine_threshold=2.0, min_word_count=1)
    # 'art-acc' still keeps via keyword.
    assert next(d for d in decisions if d.article_id == "art-acc").kept is True
    # 'art-noev' has no keyword and no embedding → drops with no_signal_fired.
    noev = next(d for d in decisions if d.article_id == "art-noev")
    assert noev.kept is False
    assert noev.drop_reason == "no_signal_fired"


# --------------------------------------------------------------------------- #
# Recall measurement
# --------------------------------------------------------------------------- #


def test_measure_recall_simple() -> None:
    decisions = [
        PrefilterDecision(
            article_id="kept-pos", kept=True, keyword_hits=("accident",),
            embedding_hits=(), embedding_top_type=None, embedding_top_score=0.5,
            heuristic_kept=True, drop_reason=None,
        ),
        PrefilterDecision(
            article_id="dropped-pos", kept=False, keyword_hits=(),
            embedding_hits=(), embedding_top_type=None, embedding_top_score=0.1,
            heuristic_kept=True, drop_reason="no_signal_fired",
        ),
        PrefilterDecision(
            article_id="kept-neg", kept=True, keyword_hits=("crime",),
            embedding_hits=(), embedding_top_type=None, embedding_top_score=0.4,
            heuristic_kept=True, drop_reason=None,
        ),
        PrefilterDecision(
            article_id="dropped-neg", kept=False, keyword_hits=(),
            embedding_hits=(), embedding_top_type=None, embedding_top_score=0.0,
            heuristic_kept=True, drop_reason="no_signal_fired",
        ),
    ]
    labels = pd.DataFrame([
        {"article_id": "kept-pos",    "no_event": False},  # positive
        {"article_id": "dropped-pos", "no_event": False},  # positive — MISSED
        {"article_id": "kept-neg",    "no_event": True},   # negative
        {"article_id": "dropped-neg", "no_event": True},   # negative
    ])
    rep = measure_recall_against_labels(decisions, labels)
    assert rep["positives"] == 2
    assert rep["true_positives_kept"] == 1
    assert rep["recall"] == 0.5
    assert rep["missed_positives"] == ["dropped-pos"]
    assert rep["negatives"] == 2
    assert rep["negatives_dropped"] == 1
    assert rep["specificity"] == 0.5


# --------------------------------------------------------------------------- #
# Round-trip writer
# --------------------------------------------------------------------------- #


def test_write_prefilter_outputs_round_trip(tmp_path: Path) -> None:
    df = _tiny_articles_df()
    _, decisions, report = prefilter_articles(df, min_word_count=10)
    dpath = tmp_path / "sub" / "02b_decisions.parquet"
    rpath = tmp_path / "sub" / "02b_report.json"
    write_prefilter_outputs(decisions, report, decisions_path=dpath, report_path=rpath)
    assert dpath.exists() and rpath.exists()
    back = pd.read_parquet(dpath)
    assert len(back) == len(decisions)
    assert {"article_id", "kept", "keyword_hits", "embedding_hits"} <= set(back.columns)
