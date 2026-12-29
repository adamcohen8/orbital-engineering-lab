"""The static Earth evaluator must not silently consume a partial or mis-scaled ICGEM field."""

import pytest

from sim.dynamics.orbit.spherical_harmonics import (
    SphericalHarmonicTerm,
    configure_spherical_harmonics_env,
    load_icgem_gfc_terms,
)


@pytest.mark.parametrize("record", ["gfct", "TRND", "dot", "asin", "acos"])
def test_time_dependent_field_cannot_lose_its_low_degrees(tmp_path, record):
    # A mixed model can have time-dependent low degrees but static high
    # degrees. Filtering only for gfc rows would silently drop the former.
    path = tmp_path / "mixed.gfc"
    path.write_text(
        "norm fully_normalized\nend_of_head\n"
        f"{record} 2 0 -4.8e-4 0 0 0 20050101\n"
        "gfc 51 1 -2e-9 1e-9\n"
    )
    selection = {"enabled": True, "degree": 70, "source": "icgem", "coeff_path": str(path)}
    with pytest.raises(ValueError, match="static ICGEM"):
        configure_spherical_harmonics_env({}, {"spherical_harmonics": selection})


@pytest.mark.parametrize("record, message", [
    ("norm schmidt", "normalization"),
    ("norm not_unnormalized", "normalization"),
    ("norm", "norm"),
    ("norm fully_normalized\nNORM unnormalized", "duplicate"),
    ("radius 6400000\nRADIUS 6000000", "duplicate"),
    ("earth_gravity_constant 4e14\nEARTH_GRAVITY_CONSTANT 3e14", "duplicate"),
    ("gfc 3 1 0.01", "coefficient"),
    ("GFC 2 2 1e-6 -2e-6", "duplicate"),
])
def test_invalid_field_cannot_change_scale_or_silently_lose_records(tmp_path, record, message):
    path = tmp_path / "invalid.gfc"
    path.write_text(f"{record}\ngfc 2 2 1e-6 -1e-6\n")
    with pytest.raises(ValueError, match=message):
        load_icgem_gfc_terms(path, 3)


@pytest.mark.parametrize("header, normalized", [
    ("norm fully_normalized", True), ("norm UNNORMALIZED", False), ("", True)
])
def test_static_field_preserves_explicit_conventions_and_legacy_headerless_input(tmp_path, header, normalized):
    path = tmp_path / "static.gfc"
    path.write_text(f"{header}\ngfc 2 2 1D-6 -2D-6\n")
    assert load_icgem_gfc_terms(path, 2) == [SphericalHarmonicTerm(2, 2, 1e-6, -2e-6, normalized)]


@pytest.mark.parametrize("preamble", [
    "gfct rows have been reduced to a static field.",
    "norm unnormalized",
    "gfc 2 1 1e-6 -2e-6",
    "radius 63781363",
])
def test_comment_section_is_ignored_by_both_header_and_coefficient_readers(tmp_path, preamble):
    # GFZ ICGEM-Format-2023, pp. 1–2. All lines before begin_of_head are comments.
    path = tmp_path / "commented.gfc"
    path.write_text(
        f"{preamble}\n  begin_of_head =====\n"
        "radius 6378136.3\nend_of_head =====\n"
        "gfc 2 2 1e-6 -2e-6\n"
    )
    assert load_icgem_gfc_terms(path, 2) == [SphericalHarmonicTerm(2, 2, 1e-6, -2e-6, True)]


def test_repeated_icgem_selection_is_fresh_and_content_bound(tmp_path):
    import math
    import os

    path = tmp_path / "field.gfc"
    source = (
        b"norm unnormalized\r\nradius 6378000\rearth_gravity_constant 3.986D14\n"
        b"gfc 3 2 1e-7 -2e-7\rgfc 2 0 -4.8D-4 -0.0\r\n"
    )
    path.write_bytes(source)
    stamp = path.stat()

    def selected():
        return configure_spherical_harmonics_env({}, {"spherical_harmonics": {
            "enabled": True, "source": "icgem", "coeff_path": str(path), "degree": 3, "order": 2,
        }})

    first = load_icgem_gfc_terms(path, 3, 2)
    second = selected()
    assert first == second["spherical_harmonics_terms"]
    assert first[0] is not second["spherical_harmonics_terms"][0]
    assert second["spherical_harmonics_reference_radius_km"] == 6378.0
    assert second["spherical_harmonics_mu_km3_s2"] == 398600.0
    assert not second["_compiled_spherical_harmonics_terms"].all_normalized
    assert math.copysign(1.0, first[-1].s_nm) == -1.0
    assert load_icgem_gfc_terms(path, 3, 0) == first[1:]
    assert load_icgem_gfc_terms(path, 2, 2) == first[1:]
    first.clear()
    assert len(load_icgem_gfc_terms(path, 3, 2)) == 2

    path.write_bytes(source.replace(b"6378000", b"6379000").replace(b"1e-7", b"2e-7"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    changed = selected()
    assert changed["spherical_harmonics_reference_radius_km"] == 6379.0
    assert changed["spherical_harmonics_terms"][0].c_nm == 2e-7

    path.write_bytes(source.replace(b"gfc 3", b"dot 3"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match="static ICGEM"):
        selected()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        selected()
