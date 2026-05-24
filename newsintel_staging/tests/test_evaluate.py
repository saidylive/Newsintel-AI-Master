"""Tests for ``newsintel_staging.pipeline.evaluate``."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from newsintel_staging.pipeline.evaluate import (
    EvaluationMetrics,
    compute_pipeline_metrics,
    load_llm_call_log,
    write_metrics_json,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _canonical_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"article_id": "a1", "source": "thedailystar"},
        {"article_id": "a2", "source": "thedailystar"},
        {"article_id": "a3", "source": "thefinancialexpress"},
    ])


def _pass1_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "article_id": "a1", "no_event": False,
            "events": [{"event_type": "accident", "confidence": 0.9},
                       {"event_type": "crime", "confidence": 0.95}],
            "has_accident": True, "has_disaster": False, "has_crop_report": False, "has_crime": True,
        },
        {
            "article_id": "a2", "no_event": True, "events": [],
            "has_accident": False, "has_disaster": False, "has_crop_report": False, "has_crime": False,
        },
        {
            "article_id": "a3", "no_event": False,
            "events": [{"event_type": "disaster", "confidence": 0.6}],
            "has_accident": False, "has_disaster": True, "has_crop_report": False, "has_crime": False,
        },
    ])


def _verify_report() -> dict:
    return {
        "input_events": 10, "passed": 7, "passed_with_warnings": 1,
        "dropped_no_spans_resolved": 2, "dropped_missing_article": 0,
        "span_resolution_rate": 0.8,
        "range_warnings_by_field": {"accident.death_count": 1},
        "per_type_input": {"accident": 3, "crime": 5, "disaster": 2},
    }


def _location_report() -> dict:
    return {
        "input_events": 8, "events_with_location_text": 6,
        "resolved_exact": 4, "resolved_fuzzy": 1, "unresolved": 1, "outside_bd_bbox": 0,
        "per_type_resolved": {"accident": 2, "crime": 3},
        "unresolved_reasons": {"no_match": 1},
    }


def _number_report() -> dict:
    return {
        "input_events": 8, "input_numeric_field_slots": 5,
        "emitted_numeric_values": 5, "located_in_body": 4, "not_located": 1,
        "free_text_amounts_parsed": 1, "free_text_amounts_failed": 0,
        "per_field_emitted": {"death_count": 3, "damage_amount_text": 1, "victim_count": 1},
    }


def _cluster_report() -> dict:
    return {
        "input_events": 8, "incidents_emitted": 6,
        "incidents_by_type": {"accident": 3, "crime": 2, "disaster": 1},
        "member_count_histogram": {"1": 4, "2": 2},
        "multi_member_incidents": 2,
        "number_history_rows": 5,
        "events_with_unresolved_location": 1,
    }


def _incidents_by_type() -> dict[str, pd.DataFrame]:
    return {
        "accident": pd.DataFrame([
            {"incident_id": "i1", "member_count": 1,
             "members": [{"article_id": "a1"}]},
            {"incident_id": "i2", "member_count": 2,
             "members": [{"article_id": "a1"}, {"article_id": "a2"}]},
        ]),
        "crime": pd.DataFrame([
            {"incident_id": "i3", "member_count": 1,
             "members": [{"article_id": "a3"}]},
        ]),
    }


def _llm_log_rows() -> list[dict]:
    return [
        {"pass": "pass1", "provider": "groq", "model": "llama-3.3-70b-versatile",
         "est_cost_usd": 0.0001, "prompt_tokens": 800, "completion_tokens": 80, "error": None},
        {"pass": "pass1", "provider": "groq", "model": "llama-3.3-70b-versatile",
         "est_cost_usd": 0.0001, "prompt_tokens": 700, "completion_tokens": 60, "error": None},
        {"pass": "pass2_crime", "provider": "ollama", "model": "qwen2.5:7b-instruct",
         "est_cost_usd": 0.0,    "prompt_tokens": 1200, "completion_tokens": 100, "error": None},
        {"pass": "pass2_crime", "provider": "ollama", "model": "qwen2.5:7b-instruct",
         "est_cost_usd": 0.0,    "prompt_tokens": 1100, "completion_tokens": 90, "error": "schema_validation"},
    ]


# --------------------------------------------------------------------------- #
# Empty / no-data path
# --------------------------------------------------------------------------- #


def test_compute_metrics_all_none_returns_empty_sections() -> None:
    m = compute_pipeline_metrics()
    assert isinstance(m, EvaluationMetrics)
    assert m.funnel == {}
    assert m.pass1 == {}
    assert m.pass2 == {}
    # cost section has the empty baseline
    assert m.cost == {"total_calls": 0, "total_usd": 0.0}


# --------------------------------------------------------------------------- #
# Per-section tests
# --------------------------------------------------------------------------- #


def test_funnel_aggregates_per_stage_counts() -> None:
    m = compute_pipeline_metrics(
        canonical_articles=_canonical_df(),
        cleaned_dedup_report={
            "input_rows": 3, "output_rows": 2,
            "dropped_empty_body": 0, "dropped_short_body": 1, "dropped_duplicate_body_hash": 0,
            "min_body_words": 50,
        },
        pass1_filter_report={
            "input_rows": 3, "rows_kept_target_event": 2, "rows_dropped_no_event": 1,
        },
        verification_report=_verify_report(),
    )
    assert m.funnel["01_canonical_articles"] == 3
    assert m.funnel["02_cleaned_articles"] == 2
    assert m.funnel["04_pass1_filtered_kept"] == 2
    assert m.funnel["08_verified_kept"] == 7 + 1


def test_pass1_computes_per_type_confidence() -> None:
    m = compute_pipeline_metrics(pass1_results=_pass1_df())
    assert m.pass1["total_rows"] == 3
    assert m.pass1["no_event_count"] == 1
    assert m.pass1["no_event_share"] == round(1 / 3, 4)
    # a1 contributes accident@0.9 + crime@0.95; a3 contributes disaster@0.6
    assert m.pass1["per_type_event_count"]["accident"] == 1
    assert m.pass1["per_type_event_count"]["crime"] == 1
    assert m.pass1["per_type_event_count"]["disaster"] == 1
    dis = m.pass1["per_type_confidence"]["disaster"]
    assert dis["n"] == 1
    assert dis["mean"] == 0.6
    assert dis["below_0.7_count"] == 1


def test_pass2_computes_per_type_event_density() -> None:
    pass2 = {
        "accident": pd.DataFrame([
            {"article_id": "a1", "event_index": 0},
            {"article_id": "a1", "event_index": 1},  # 2 events from one article
        ]),
        "crime": pd.DataFrame([
            {"article_id": "a3", "event_index": 0},
        ]),
        "disaster": pd.DataFrame(),  # empty
    }
    m = compute_pipeline_metrics(pass2_event_dfs=pass2)
    assert m.pass2["total_event_rows"] == 3
    acc = m.pass2["by_type"]["accident"]
    assert acc == {"event_rows": 2, "unique_articles": 1, "events_per_article_mean": 2.0}
    assert m.pass2["by_type"]["disaster"]["event_rows"] == 0


def test_verification_section_passes_through_report() -> None:
    m = compute_pipeline_metrics(verification_report=_verify_report())
    assert m.verification["passed"] == 7
    assert m.verification["span_resolution_rate"] == 0.8
    assert m.verification["range_warnings_by_field"] == {"accident.death_count": 1}


def test_location_section_computes_attempt_rate() -> None:
    m = compute_pipeline_metrics(location_report=_location_report())
    assert m.location["resolved_exact"] == 4
    assert m.location["resolution_rate_of_attempted"] == round(5 / 6, 4)


def test_numbers_section_computes_located_rate() -> None:
    m = compute_pipeline_metrics(number_report=_number_report())
    assert m.numbers["emitted_numeric_values"] == 5
    assert m.numbers["located_in_body_rate"] == round(4 / 5, 4)


def test_clustering_section_computes_largest_per_type() -> None:
    m = compute_pipeline_metrics(
        clustering_report=_cluster_report(),
        incidents_by_type=_incidents_by_type(),
    )
    assert m.clustering["multi_member_incidents"] == 2
    assert m.clustering["largest_member_count_per_type"] == {"accident": 2, "crime": 1}


# --------------------------------------------------------------------------- #
# Cost — the heart of "is this worth the money"
# --------------------------------------------------------------------------- #


def test_cost_aggregates_across_passes_and_providers() -> None:
    m = compute_pipeline_metrics(llm_call_log_rows=_llm_log_rows())
    assert m.cost["total_calls"] == 4
    assert m.cost["total_usd"] == round(0.0001 + 0.0001, 6)
    assert m.cost["calls_by_pass"] == {"pass1": 2, "pass2_crime": 2}
    assert m.cost["calls_by_provider_model"] == {
        "groq/llama-3.3-70b-versatile": 2,
        "ollama/qwen2.5:7b-instruct": 2,
    }
    assert m.cost["calls_with_error"] == 1
    assert m.cost["tokens_in_total"] == 800 + 700 + 1200 + 1100
    assert m.cost["tokens_out_total"] == 80 + 60 + 100 + 90


# --------------------------------------------------------------------------- #
# Coverage — per-publisher reach
# --------------------------------------------------------------------------- #


def test_coverage_traces_publishers_through_pipeline() -> None:
    m = compute_pipeline_metrics(
        canonical_articles=_canonical_df(),
        pass1_results=_pass1_df(),
        incidents_by_type=_incidents_by_type(),
    )
    assert m.coverage["articles_per_source"] == {"thedailystar": 2, "thefinancialexpress": 1}
    # All 3 articles made it to pass1 input.
    assert m.coverage["pass1_input_per_source"]["thedailystar"] == 2
    # Incident contributors: a1 (thedailystar) + a2 (thedailystar) + a3 (thefinancialexpress).
    assert m.coverage["incident_contributors_per_source"]["thedailystar"] == 2
    assert m.coverage["incident_contributors_per_source"]["thefinancialexpress"] == 1


# --------------------------------------------------------------------------- #
# Log loader
# --------------------------------------------------------------------------- #


def test_load_llm_call_log_skips_blank_and_malformed_lines(tmp_path: Path) -> None:
    log = tmp_path / "llm_calls.jsonl"
    log.write_text(
        '{"pass": "pass1", "est_cost_usd": 0.001}\n'
        "\n"
        "this is not json\n"
        '{"pass": "pass2_crime", "est_cost_usd": 0.002}\n'
    )
    rows = load_llm_call_log(log)
    assert len(rows) == 2
    assert rows[0]["pass"] == "pass1"
    assert rows[1]["pass"] == "pass2_crime"


def test_load_llm_call_log_returns_empty_for_missing_file(tmp_path: Path) -> None:
    assert load_llm_call_log(tmp_path / "nonexistent.jsonl") == []


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_write_metrics_round_trip(tmp_path: Path) -> None:
    m = compute_pipeline_metrics(
        canonical_articles=_canonical_df(),
        pass1_results=_pass1_df(),
        llm_call_log_rows=_llm_log_rows(),
    )
    out = tmp_path / "subdir" / "12_evaluation_metrics.json"
    write_metrics_json(m, out)
    back = json.loads(out.read_text())
    assert back["pass1"]["total_rows"] == 3
    assert back["cost"]["total_calls"] == 4


def test_to_jsonable_is_json_serializable() -> None:
    m = compute_pipeline_metrics(pass1_results=_pass1_df())
    # Round-trips through json.dumps without error.
    json.dumps(m.to_jsonable(), default=str)
