"""Tests for ``newsintel_staging.pipeline.pass2_runner``. Uses a stub client."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.llm.base import LLMClientError
from newsintel_staging.pipeline.pass2_runner import (
    pass2_outputs_to_dataframe,
    run_pass2,
    write_pass2_parquet,
)
from newsintel_staging.schemas.article import CanonicalArticle
from newsintel_staging.schemas.events import (
    AccidentEvent,
    AccidentPass2Output,
    CrimeEvent,
    CrimePass2Output,
)


# --------------------------------------------------------------------------- #
# Stub client
# --------------------------------------------------------------------------- #


class _StubPass2Client:
    """Returns a canned output per (article_id, event_type) pair."""

    def __init__(self, responses: dict, fail_ids: set[str] | None = None) -> None:
        self.responses = responses
        self.fail_ids = fail_ids or set()
        self.calls: list[tuple[str, str]] = []

    def extract(self, article: CanonicalArticle, event_type: str):
        self.calls.append((article.article_id, event_type))
        if article.article_id in self.fail_ids:
            raise LLMClientError(f"forced failure for {article.article_id}")
        key = (article.article_id, event_type)
        if key not in self.responses:
            raise LLMClientError(f"no canned response for {key}")
        return self.responses[key]


def _row(i: int) -> dict:
    return {
        "article_id": f"id-{i}",
        "title": f"Title {i}",
        "body": f"Body text for article {i} with enough content.",
        "url": f"https://x/{i}",
        "source": "thedailystar",
        "published_at": None,
        "collected_at": None,
        "language": "en",
        "body_hash": "0" * 32,
        "word_count": 8,
    }


def _df(n: int) -> pd.DataFrame:
    return pd.DataFrame([_row(i) for i in range(n)])


def _accident(aid: str, deaths: int = 1) -> AccidentPass2Output:
    return AccidentPass2Output(
        article_id=aid,
        events=[
            AccidentEvent(
                article_id=aid,
                accident_subtype="road",
                death_count=deaths,
                summary="Stub summary",
                evidence_spans=[{"field": "body", "text": "Stub evidence."}],
                confidence=0.9,
            )
        ],
    )


def _crime(aid: str, n_events: int = 1) -> CrimePass2Output:
    return CrimePass2Output(
        article_id=aid,
        events=[
            CrimeEvent(
                article_id=aid,
                crime_subtype="robbery",
                summary=f"Incident {i}",
                evidence_spans=[{"field": "body", "text": f"Incident {i} happened."}],
                confidence=0.9,
            )
            for i in range(n_events)
        ],
    )


# --------------------------------------------------------------------------- #
# run_pass2
# --------------------------------------------------------------------------- #


def test_run_pass2_classifies_every_row() -> None:
    df = _df(3)
    responses = {(f"id-{i}", "accident"): _accident(f"id-{i}") for i in range(3)}
    client = _StubPass2Client(responses)
    results, failures, report = run_pass2(df, client, event_type="accident")
    assert len(results) == 3
    assert failures == []
    assert report.requested == 3 and report.succeeded == 3 and report.failed == 0


def test_run_pass2_respects_limit() -> None:
    df = _df(5)
    responses = {(f"id-{i}", "accident"): _accident(f"id-{i}") for i in range(5)}
    client = _StubPass2Client(responses)
    results, _, report = run_pass2(df, client, event_type="accident", limit=2)
    assert len(results) == 2
    assert report.attempted == 2
    assert [c[0] for c in client.calls] == ["id-0", "id-1"]


def test_run_pass2_skip_ids_bypasses_those_articles() -> None:
    df = _df(4)
    responses = {(f"id-{i}", "crime"): _crime(f"id-{i}") for i in range(4)}
    client = _StubPass2Client(responses)
    results, _, report = run_pass2(df, client, event_type="crime", skip_ids={"id-0", "id-3"})
    assert {r.article_id for r in results} == {"id-1", "id-2"}
    assert report.skipped == 2


def test_run_pass2_records_failures_without_raising() -> None:
    df = _df(3)
    responses = {(f"id-{i}", "accident"): _accident(f"id-{i}") for i in range(3)}
    client = _StubPass2Client(responses, fail_ids={"id-1"})
    results, failures, report = run_pass2(df, client, event_type="accident")
    assert len(results) == 2
    assert len(failures) == 1 and failures[0].article_id == "id-1"
    assert report.succeeded == 2 and report.failed == 1


# --------------------------------------------------------------------------- #
# pass2_outputs_to_dataframe
# --------------------------------------------------------------------------- #


def test_pass2_outputs_to_dataframe_empty_has_columns() -> None:
    df = pass2_outputs_to_dataframe([], event_type="accident")
    assert set(df.columns) == {"article_id", "event_index", "event", "event_type"}
    assert df.empty


def test_pass2_outputs_to_dataframe_flattens_multi_event_articles() -> None:
    outputs = [
        _accident("id-0", deaths=2),                  # 1 event
        _crime("id-1", n_events=3),                   # 3 events
        AccidentPass2Output(article_id="id-2", events=[]),  # 0 events — should disappear
    ]
    # Mixing types here is fine — the function takes the event_type label.
    df = pass2_outputs_to_dataframe(outputs, event_type="mixed")

    # id-0 contributes 1 row, id-1 contributes 3 rows, id-2 contributes 0 rows.
    assert len(df) == 4
    by_article = df.groupby("article_id")["event_index"].apply(list).to_dict()
    assert by_article["id-0"] == [0]
    assert by_article["id-1"] == [0, 1, 2]
    assert "id-2" not in by_article
    assert (df["event_type"] == "mixed").all()


def test_write_pass2_parquet_round_trip(tmp_path: Path) -> None:
    outputs = [_accident("id-0"), _accident("id-1")]
    df_in = pass2_outputs_to_dataframe(outputs, event_type="accident")
    out = tmp_path / "subdir" / "05_pass2_accident.parquet"
    write_pass2_parquet(df_in, out)
    assert out.exists()
    df_back = pd.read_parquet(out)
    assert df_back.shape == df_in.shape
    assert set(df_back["article_id"]) == {"id-0", "id-1"}
