"""Tests for ``newsintel_staging.pipeline.pass1_runner``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.pipeline.pass1_runner import (
    pass1_outputs_to_dataframe,
    run_pass1,
    write_pass1_parquet,
)
from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.pass1 import Pass1Event, Pass1Output


# --------------------------------------------------------------------------- #
# Stub Pass-1 client (no LLM)
# --------------------------------------------------------------------------- #


class _StubPass1Client:
    """Maps article_id -> canned response, optionally failing some ids."""

    def __init__(
        self,
        responses: dict[str, Pass1Output],
        fail_ids: set[str] | None = None,
    ) -> None:
        self.responses = responses
        self.fail_ids = fail_ids or set()
        self.calls: list[str] = []

    def classify(self, article: CanonicalArticle) -> Pass1Output:
        self.calls.append(article.article_id)
        if article.article_id in self.fail_ids:
            raise LLMClientError(f"forced failure for {article.article_id}")
        return self.responses[article.article_id]


def _row(i: int) -> dict[str, Any]:
    return {
        "article_id": f"id-{i}",
        "title": f"Title {i}",
        "body": f"Body number {i} text",
        "url": f"https://x/{i}",
        "source": "thedailystar",
        "published_at": None,
        "collected_at": None,
        "language": "en",
        "body_hash": "0" * 32,
        "word_count": 4,
    }


def _df(n: int) -> pd.DataFrame:
    return pd.DataFrame([_row(i) for i in range(n)])


def _ok(article_id: str, event_type: str = "accident", conf: float = 0.9) -> Pass1Output:
    return Pass1Output(
        article_id=article_id,
        no_event=False,
        events=[
            Pass1Event(
                event_type=event_type,
                evidence_text="evidence sentence",
                evidence_field="body",
                confidence=conf,
            )
        ],
    )


def _none(article_id: str) -> Pass1Output:
    return Pass1Output(article_id=article_id, no_event=True, events=[])


# --------------------------------------------------------------------------- #
# run_pass1
# --------------------------------------------------------------------------- #


def test_run_pass1_classifies_every_row() -> None:
    df = _df(3)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(3)}
    client = _StubPass1Client(responses)

    results, failures, report = run_pass1(df, client)

    assert len(results) == 3
    assert failures == []
    assert report.requested == 3
    assert report.attempted == 3
    assert report.skipped == 0
    assert report.failed == 0


def test_run_pass1_respects_limit() -> None:
    df = _df(10)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(10)}
    client = _StubPass1Client(responses)

    results, failures, report = run_pass1(df, client, limit=4)

    assert len(results) == 4
    assert report.attempted == 4
    assert report.skipped == 0
    assert client.calls == [f"id-{i}" for i in range(4)]


def test_run_pass1_skips_ids() -> None:
    df = _df(5)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(5)}
    client = _StubPass1Client(responses)

    results, failures, report = run_pass1(df, client, skip_ids={"id-0", "id-2"})

    assert {r.article_id for r in results} == {"id-1", "id-3", "id-4"}
    assert report.skipped == 2
    assert report.attempted == 3
    assert "id-0" not in client.calls
    assert "id-2" not in client.calls


def test_run_pass1_records_failures_without_raising() -> None:
    df = _df(3)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(3)}
    client = _StubPass1Client(responses, fail_ids={"id-1"})

    results, failures, report = run_pass1(df, client)

    assert len(results) == 2
    assert len(failures) == 1
    assert failures[0].article_id == "id-1"
    assert "forced failure" in failures[0].error
    assert report.succeeded == 2
    assert report.failed == 1


# --------------------------------------------------------------------------- #
# pass1_outputs_to_dataframe
# --------------------------------------------------------------------------- #


def test_pass1_outputs_to_dataframe_empty_returns_columns() -> None:
    df = pass1_outputs_to_dataframe([])
    expected = {
        "article_id", "no_event", "events", "event_types",
        "has_accident", "has_disaster", "has_crop_report", "has_crime",
        "top_confidence",
    }
    assert set(df.columns) == expected
    assert df.empty


def test_pass1_outputs_to_dataframe_handles_crime_type() -> None:
    outputs = [
        Pass1Output(
            article_id="id-crime",
            no_event=False,
            events=[
                Pass1Event(
                    event_type="crime",
                    evidence_text="Police arrested three suspects in connection with the robbery.",
                    evidence_field="body",
                    confidence=0.88,
                )
            ],
        ),
    ]
    df = pass1_outputs_to_dataframe(outputs)
    row = df.iloc[0]
    assert bool(row["has_crime"]) is True
    assert bool(row["has_accident"]) is False
    assert row["event_types"] == ["crime"]
    assert row["top_confidence"] == 0.88


def test_pass1_outputs_to_dataframe_derived_columns() -> None:
    outputs = [
        _ok("id-0", event_type="accident", conf=0.9),
        Pass1Output(
            article_id="id-1",
            no_event=False,
            events=[
                Pass1Event(event_type="disaster", evidence_text="a", evidence_field="body", confidence=0.7),
                Pass1Event(event_type="crop_report", evidence_text="b", evidence_field="title", confidence=0.6),
            ],
        ),
        _none("id-2"),
    ]
    df = pass1_outputs_to_dataframe(outputs)

    assert len(df) == 3
    row0 = df[df["article_id"] == "id-0"].iloc[0]
    assert bool(row0["has_accident"]) is True
    assert bool(row0["has_disaster"]) is False
    assert row0["top_confidence"] == 0.9
    row1 = df[df["article_id"] == "id-1"].iloc[0]
    assert sorted(row1["event_types"]) == ["crop_report", "disaster"]
    assert row1["top_confidence"] == 0.7
    row2 = df[df["article_id"] == "id-2"].iloc[0]
    assert bool(row2["no_event"]) is True
    assert list(row2["event_types"]) == []
    assert pd.isna(row2["top_confidence"])


# --------------------------------------------------------------------------- #
# write_pass1_parquet
# --------------------------------------------------------------------------- #


def test_run_pass1_checkpoint_callback_fires_every_n() -> None:
    df = _df(10)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(10)}
    client = _StubPass1Client(responses)

    checkpoints: list[tuple[int, int]] = []
    def cb(results, failures, attempted):
        checkpoints.append((attempted, len(results)))

    run_pass1(df, client, checkpoint_every=3, checkpoint_callback=cb)

    # Periodic fires at 3, 6, 9. Then final fire at 10.
    attempted_seq = [c[0] for c in checkpoints]
    assert attempted_seq == [3, 6, 9, 10]


def test_run_pass1_no_checkpoint_callback_means_no_fires() -> None:
    df = _df(3)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(3)}
    client = _StubPass1Client(responses)
    # No exception, callback never invoked since None.
    run_pass1(df, client, checkpoint_every=2, checkpoint_callback=None)


def test_run_pass1_checkpoint_exception_does_not_stop_loop() -> None:
    df = _df(3)
    responses = {f"id-{i}": _ok(f"id-{i}") for i in range(3)}
    client = _StubPass1Client(responses)
    def bad_cb(results, failures, attempted):
        raise RuntimeError("boom")
    results, failures, report = run_pass1(df, client, checkpoint_every=1, checkpoint_callback=bad_cb)
    assert len(results) == 3
    assert report.succeeded == 3


def test_write_pass1_parquet_round_trip(tmp_path: Path) -> None:
    outputs = [_ok("id-0"), _none("id-1")]
    df_in = pass1_outputs_to_dataframe(outputs)
    out = tmp_path / "subdir" / "03_pass1_results.parquet"
    write_pass1_parquet(df_in, out)

    assert out.exists()
    df_back = pd.read_parquet(out)
    assert df_back.shape == df_in.shape
    assert set(df_back["article_id"]) == {"id-0", "id-1"}
