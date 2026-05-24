"""Tests for ``newsintel_staging.geo.gazetteer``.

Uses a 6-row inline TSV fixture (not BD.txt) so tests are fast and
deterministic. A separate integration test exercises the real bundle.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from newsintel_staging.geo.gazetteer import (
    DEFAULT_BD_TXT_PATH,
    Gazetteer,
    _normalize_token,
    load_default_bd_gazetteer,
    load_gazetteer_from_path,
)


# --------------------------------------------------------------------------- #
# Inline TSV fixture (GeoNames country-dump format: 19 tab-separated columns)
# --------------------------------------------------------------------------- #


# columns: id, name, asciiname, alternatenames, lat, lon, fclass, fcode,
#          country, cc2, adm1, adm2, adm3, adm4, population, elev, dem, tz, mod_date
_TINY_BD_ROWS = [
    # ADM1 Dhaka division
    "1185241\tDhaka Division\tDhaka Division\tDhaka,Dhaka Division\t23.8\t90.4\tA\tADM1\tBD\t\t81\t\t\t\t36054418\t\t10\tAsia/Dhaka\t2020-01-01",
    # ADM2 Tangail district (in Dhaka division)
    "1336135\tTangail\tTangail\tTangail,Tangail District\t24.25\t89.92\tA\tADM2\tBD\t\t81\t38\t\t\t3605083\t\t10\tAsia/Dhaka\t2020-01-01",
    # ADM3 Mirzapur upazila (in Tangail)
    "1336321\tMirzapur\tMirzapur\tMirzapur,Mirzapur Upazila\t24.10\t90.10\tA\tADM3\tBD\t\t81\t38\t01\t\t411000\t\t10\tAsia/Dhaka\t2020-01-01",
    # PPL Mirzapur town (same name, lower priority than ADM3)
    "1336322\tMirzapur Bazar\tMirzapur Bazar\tMirzapur Bazar\t24.10\t90.10\tP\tPPL\tBD\t\t81\t38\t01\t\t5000\t\t10\tAsia/Dhaka\t2020-01-01",
    # PPL Dhaka City (capital)
    "1185241\tDhaka\tDhaka\tDhaka,Dacca\t23.71\t90.41\tP\tPPLC\tBD\t\t81\t30\t\t\t15000000\t\t10\tAsia/Dhaka\t2020-01-01",
    # PPL outside BD bbox (for bbox test)
    "9999999\tKolkata\tKolkata\tKolkata,Calcutta\t22.57\t88.36\tP\tPPL\tBD\t\t99\t99\t99\t\t14000000\t\t10\tAsia/Dhaka\t2020-01-01",
]


@pytest.fixture()
def tiny_tsv(tmp_path: Path) -> Path:
    p = tmp_path / "tiny_bd.txt"
    p.write_text("\n".join(_TINY_BD_ROWS) + "\n", encoding="utf-8")
    return p


@pytest.fixture()
def gz(tiny_tsv: Path) -> Gazetteer:
    return load_gazetteer_from_path(tiny_tsv)


# --------------------------------------------------------------------------- #
# Normalization helper
# --------------------------------------------------------------------------- #


def test_normalize_lowercases_and_strips_punctuation() -> None:
    assert _normalize_token("Mirzapur") == "mirzapur"
    assert _normalize_token("  Mirzapur, ") == "mirzapur"
    assert _normalize_token("Tangail's") == "tangails"


# --------------------------------------------------------------------------- #
# Loader sanity
# --------------------------------------------------------------------------- #


def test_loader_raises_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_gazetteer_from_path(tmp_path / "nonexistent.txt")


def test_loader_parses_all_rows(gz: Gazetteer) -> None:
    assert len(gz.records) == 6


def test_loader_builds_adm_lookups(gz: Gazetteer) -> None:
    assert "81" in gz._adm1_name
    assert gz._adm1_name["81"].name == "Dhaka Division"
    assert ("81", "38") in gz._adm2_name
    assert gz._adm2_name[("81", "38")].name == "Tangail"


def test_loader_indexes_alt_names(gz: Gazetteer) -> None:
    # "Dacca" is an alt-name of Dhaka — looking it up should find the city.
    assert "dacca" in gz._index
    assert gz._index["dacca"][0].name == "Dhaka"


# --------------------------------------------------------------------------- #
# Resolve — happy paths
# --------------------------------------------------------------------------- #


def test_resolve_exact_match_returns_mention_with_lat_lon(gz: Gazetteer) -> None:
    m = gz.resolve("Tangail")
    assert m.geonames_id is not None
    assert m.matched_name == "Tangail"
    assert m.feature_code == "ADM2"
    assert m.country == "BD"
    assert m.division == "Dhaka Division"
    assert m.district == "Tangail"
    assert m.latitude == 24.25
    assert m.longitude == 89.92
    assert m.match_score == 1.0
    assert m.unresolved_reason is None


def test_resolve_picks_higher_admin_priority_among_homonyms(gz: Gazetteer) -> None:
    # "Mirzapur" matches both an ADM3 row and a PPL row. ADM3 should win.
    m = gz.resolve("Mirzapur")
    assert m.feature_code == "ADM3"
    assert m.upazila == "Mirzapur"


def test_resolve_multi_token_input_picks_best(gz: Gazetteer) -> None:
    m = gz.resolve("near Mirzapur in Tangail")
    # Both tokens resolve; ADM2 'Tangail' beats ADM3 'Mirzapur' by priority.
    assert m.geonames_id is not None
    assert m.matched_name == "Tangail"
    assert m.feature_code == "ADM2"


def test_resolve_strips_stopwords(gz: Gazetteer) -> None:
    # "highway" / "area" / "upazila" should be ignored as candidates.
    m = gz.resolve("Mirzapur upazila area")
    assert m.geonames_id is not None
    assert m.matched_name == "Mirzapur"


def test_resolve_alt_name_works(gz: Gazetteer) -> None:
    m = gz.resolve("Dacca")
    assert m.geonames_id is not None
    assert m.matched_name == "Dhaka"


# --------------------------------------------------------------------------- #
# Resolve — failure paths
# --------------------------------------------------------------------------- #


def test_resolve_empty_input_unresolved() -> None:
    gz = Gazetteer([])  # empty records
    m = gz.resolve("")
    assert m.geonames_id is None
    assert m.unresolved_reason == "empty_input"


def test_resolve_no_candidate_tokens(gz: Gazetteer) -> None:
    m = gz.resolve("of in the at")  # only stopwords
    assert m.geonames_id is None
    assert m.unresolved_reason == "no_candidate_tokens"


def test_resolve_unmatched_returns_unresolved(gz: Gazetteer) -> None:
    m = gz.resolve("Thiswordisnotaplacenameanywhere")
    assert m.geonames_id is None
    assert m.unresolved_reason == "no_match"


def test_resolve_fuzzy_match_within_threshold(gz: Gazetteer) -> None:
    # Misspelling — fuzzy fallback should still match "Mirzapur".
    m = gz.resolve("Mirzpur")
    assert m.geonames_id is not None
    assert m.matched_name == "Mirzapur"
    assert 0 < m.match_score < 1.0  # less than perfect


# --------------------------------------------------------------------------- #
# Integration — load the real bundled BD.txt
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not DEFAULT_BD_TXT_PATH.is_file(), reason="BD.txt not bundled")
def test_real_bd_gazetteer_loads_and_resolves_dhaka() -> None:
    gz = load_default_bd_gazetteer()
    assert len(gz.records) > 10_000  # ~59k rows in real BD.txt
    m = gz.resolve("Dhaka")
    assert m.geonames_id is not None
    assert m.country == "BD"
    assert 23.0 <= m.latitude <= 24.5
    assert 90.0 <= m.longitude <= 91.0


@pytest.mark.skipif(not DEFAULT_BD_TXT_PATH.is_file(), reason="BD.txt not bundled")
def test_real_bd_gazetteer_resolves_dryrun_locations() -> None:
    """Smoke test on actual location strings the Pass-2 LLM emitted."""
    gz = load_default_bd_gazetteer()
    locations = [
        "Narsingdi Bara Bazar area",
        "near Mirzapur in Tangail",
        "Dhaka-Sylhet highway",
        "Patnitala, Naogaon",
        "Tangail's Ghatail upazila",
        "Pabna's Santhia upazila",
        "Sunamganj, Sirajganj district",
    ]
    resolved_count = 0
    for loc in locations:
        m = gz.resolve(loc)
        if m.geonames_id is not None:
            resolved_count += 1
    # We expect to resolve the vast majority of real Pass-2 outputs.
    assert resolved_count >= len(locations) - 1, (
        f"only {resolved_count}/{len(locations)} resolved"
    )
