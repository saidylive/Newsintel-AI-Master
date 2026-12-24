"""The shared split must never put the same or a near-identical text on two sides."""
import random

from ml.common.splits import (
    assign,
    near_duplicate_groups,
    normalize_text,
    purge_leaks,
)

WORDS = [f"word{i}" for i in range(2000)]


def _article(seed: int) -> str:
    return " ".join(random.Random(seed).choices(WORDS, k=120))


def test_reprints_share_a_group():
    original = _article(1)
    texts = [original, original.upper() + " !", original + " updated today", _article(2)]
    groups = near_duplicate_groups(["a", "b", "c", "d"], texts)
    assert groups == {"a": "a", "b": "a", "c": "a", "d": "d"}


def test_empty_bodies_are_not_duplicates():
    assert near_duplicate_groups(["a", "b"], ["", ""]) == {"a": "a", "b": "b"}


def test_bangla_vowel_signs_survive_normalising():
    assert normalize_text("ঢাকায়, বাস।") == normalize_text("ঢাকায় বাস")
    assert normalize_text("কি") != normalize_text("কা")


def test_assignment_is_deterministic_and_roughly_80_10_10():
    splits = [assign(str(i)) for i in range(5000)]
    assert splits == [assign(str(i)) for i in range(5000)]
    assert 0.77 < splits.count("train") / 5000 < 0.83
    assert 0.08 < splits.count("test") / 5000 < 0.12


def test_purge_keeps_the_test_copy():
    splits = {"train": [{"t": "x"}, {"t": "y"}], "valid": [{"t": "x"}, {"t": "z"}], "test": [{"t": "x"}]}
    removed = purge_leaks(splits, key=lambda r: r["t"])
    assert removed == {"valid": 1, "train": 1}
    assert [r["t"] for r in splits["train"]] == ["y"]
    assert [r["t"] for r in splits["test"]] == ["x"]
