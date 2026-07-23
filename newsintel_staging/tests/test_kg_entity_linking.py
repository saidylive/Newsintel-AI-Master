"""Tests for entity linking (nb06 tables + case-index / repeated-token layers)."""

from __future__ import annotations

from newsintel_staging.kg.entity_linking import (
    CANONICAL_INDEX,
    _collapse_repeated_tokens,
    link_entity,
    location_parent,
    norm,
)


# -- nb06 parity: the behaviour the original notebook asserted ---------------- #

def test_nb06_smoke_assertions_still_hold():
    assert link_entity("ঢাকায়") == "Dhaka"      # Bangla suffix strip → alias
    assert link_entity("ট্রাকের") == "truck"


def test_bangla_to_english_aliases():
    assert link_entity("সিলেট") == "Sylhet"
    assert link_entity("চট্টগ্রাম") == "Chattogram"
    assert link_entity("বন্যা") == "flood"


def test_english_spelling_variants():
    assert link_entity("chittagong") == "Chattogram"
    assert link_entity("Chittagong") == "Chattogram"
    assert link_entity("barisal") == "Barishal"


# -- the graph duplicates this layer was added to fix ------------------------ #

def test_uppercase_folds_onto_canonical():
    """'SYLHET' was a separate LOCATION node from 'Sylhet' in the graph."""
    assert link_entity("SYLHET") == "Sylhet"
    assert link_entity("DHAKA") == "Dhaka"


def test_repeated_token_collapse():
    """'Sylhet\\nSYLHET' (headline+dateline) became its own node."""
    assert link_entity("Sylhet SYLHET") == "Sylhet"
    assert link_entity("Sylhet\nSYLHET") == "Sylhet"
    assert _collapse_repeated_tokens("Dhaka dhaka") == "Dhaka"


def test_multiword_names_are_not_collapsed():
    """Adjacent-duplicate collapse must not damage genuine multi-word names."""
    assert link_entity("Cox's Bazar") == "Cox's Bazar"
    assert link_entity("Bangladesh Police") == "Bangladesh Police"
    assert _collapse_repeated_tokens("Fire Service") == "Fire Service"


def test_newlines_and_whitespace_normalized():
    assert norm("Sylhet\n  SYLHET") == "Sylhet SYLHET"
    assert link_entity("  Dhaka  ") == "Dhaka"


# -- conservatism: never invent a merge -------------------------------------- #

def test_unknown_entities_pass_through_unchanged():
    assert link_entity("Tejgaon Station") == "Tejgaon Station"
    assert link_entity("Rangamati-Khagrachhari road") == "Rangamati-Khagrachhari road"


def test_multi_place_mentions_are_left_intact():
    """Splitting 'X and Y' is a semantic change — out of scope for linking."""
    assert link_entity("Sylhet and Sunamganj") == "Sylhet and Sunamganj"


def test_empty_input():
    assert link_entity("") == ""
    assert link_entity(None) == "None" or link_entity(None) == ""


# -- index + hierarchy -------------------------------------------------------- #

def test_canonical_index_maps_alias_keys_to_canonical():
    # 'Chittagong' is a gazetteer entry AND an alias key — must resolve to the
    # canonical spelling, not to itself.
    assert CANONICAL_INDEX["chittagong"] == "Chattogram"
    assert CANONICAL_INDEX["sylhet"] == "Sylhet"


def test_location_parent_works_through_linking():
    assert location_parent("সাভার") == "Dhaka"     # Bangla → Savar → Dhaka
    assert location_parent("SAVAR") == "Dhaka"
    assert location_parent("Tejgaon Station") is None
