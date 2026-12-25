"""Gold-300 agreement metrics vs hand-computed values (SYNTHETIC labels)."""
from __future__ import annotations

import math

from ml.evaluation.gold300 import agreement as ag
from tests.gold300_synth import gold_row


def test_cohen_kappa_hand_computed():
    # a=[1,1,0,0], b=[1,0,0,0]: po=.75, pe=.5*.25+.5*.75=.5 -> kappa=.5
    assert math.isclose(ag.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]), 0.5)
    # 2x2 table (yy=20, yn=5, ny=10, nn=15): po=.7, pe=.5*.6+.5*.4=.5 -> .4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert math.isclose(ag.cohen_kappa(a, b), 0.4)
    assert ag.cohen_kappa([1, 1], [1, 1]) is None  # pe == 1 -> undefined
    assert ag.cohen_kappa([], []) is None


def test_krippendorff_alpha_hand_computed():
    # units (1,1),(1,0),(0,0),(0,0): o11=2,o10=o01=1,o00=4; n=8,n1=3,n0=5
    # alpha = 1 - 7*2/(2*3*5) = 8/15
    assert math.isclose(ag.krippendorff_alpha_nominal([(1, 1), (1, 0), (0, 0), (0, 0)]), 8 / 15)
    assert ag.krippendorff_alpha_nominal([(1, 1), (0, 0), (1, 1)]) == 1.0
    # unit with a single rater is ignored
    assert ag.krippendorff_alpha_nominal([(1, 1), (0, 0), (1, None)]) == 1.0
    assert ag.krippendorff_alpha_nominal([(1, 1), (1, 1)]) is None  # one category only
    # complete disagreement of two categories -> negative alpha
    assert ag.krippendorff_alpha_nominal([(1, 0), (0, 1)]) < 0


def test_span_f1_exact_vs_overlap():
    a, b = [(0, 5), (10, 15)], [(0, 5), (12, 20)]
    assert ag.span_counts(a, b, "exact") == (1, 1, 1)
    assert ag.span_counts(a, b, "overlap") == (2, 0, 0)
    assert ag.f1_from(1, 1, 1) == 0.5
    assert ag.f1_from(0, 0, 0) is None
    # one-to-one: a single B span cannot match two A spans
    assert ag.span_counts([(0, 5), (3, 8)], [(0, 8)], "overlap") == (1, 0, 1)


def _pair():
    body = "x" * 40
    sp = lambda s, e, t="accident": {"start": s, "end": e, "text": body[s:e], "event_type": t}  # noqa: E731
    A = [gold_row("a1", ["accident"], body, [sp(0, 5)], counts={"death_count": 2, "injury_count": None, "affected_count": None}),
         gold_row("a2", ["crop_report"], body, [sp(10, 20, "crop_report")]),
         gold_row("a3", [], body),
         gold_row("a4", ["crime"], body, [sp(0, 5, "crime")])]
    B = [gold_row("a1", ["accident"], body, [sp(0, 6)], counts={"death_count": 2, "injury_count": 1, "affected_count": None}),
         gold_row("a2", ["crop_report"], body, [sp(10, 20, "crop_report")]),
         gold_row("a3", [], body),
         gold_row("a4", ["accident"], body, [sp(0, 5)])]
    return A, B


def test_agreement_report_structure_and_crop_separate():
    A, B = _pair()
    rep = ag.agreement(A, B, B=50, seed=1)
    assert rep["n_articles_both"] == 4
    assert "crop_report" not in rep["event_type_headline"]
    assert "crop_report" in rep["event_type_extension_crop_report"]
    assert rep["event_type_extension_crop_report"]["crop_report"]["kappa"] == 1.0
    h = rep["evidence_span_headline"]
    assert (h["exact"]["tp"], h["overlap"]["tp"]) == (1, 2)  # a4 exact (type label ignored); a1 (0,5)/(0,6) overlap only
    c = rep["counts"]
    assert c["death_count"]["exact_agreement"] == 1.0 and c["death_count"]["denominator_either_reported"] == 1
    assert c["injury_count"]["exact_agreement"] == 0.0


def test_bootstrap_is_seeded():
    A, B = _pair()
    r1 = ag.agreement(A, B, B=100, seed=5)
    r2 = ag.agreement(A, B, B=100, seed=5)
    assert r1 == r2
