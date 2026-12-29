"""WGS-72 near-Earth model boundaries against Vallado et al., AIAA 2006-6753."""

import math
from dataclasses import replace

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import (
    ogp_propagate_teme,
    ogp_propagate_teme_batch_accelerated,
    ogp_propagate_teme_batch_reference,
    ogp_propagate_teme_batch_rust,
    ogp_regime_for_elements,
    ogp_sensitivity_teme,
)
from sim.dynamics.orbit.tle import parse_tle_lines, with_tle_checksum

# DELTA 1 DEB, SGP4-VER.TLE. Variants below are synthetic switch probes.
_LINE1 = "1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985"
_LINE2 = "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774"
_OFFSETS = [0.0, 60.0, 360.0, -120.0]


def _vallado_numeric(api, element):
    satellite = api.Satrec()
    satellite.sgp4init(
        api.WGS72,
        "i",
        6251,
        element.epoch_jd_utc - 2433281.5,
        element.bstar,
        0.0,
        0.0,
        element.eccentricity,
        math.radians(element.argp_deg),
        math.radians(element.inclination_deg),
        math.radians(element.mean_anomaly_deg),
        element.mean_motion_rev_per_day / (1440.0 / math.tau),
        math.radians(element.raan_deg),
    )
    return satellite


def test_near_side_of_corrected_period_switch_without_validation_extras():
    # sgp4 2.27 C++ _vallado_numeric(api, element).sgp4_tsince(60).
    template = parse_tle_lines(_LINE1, _LINE2, require_checksum=True)
    element = replace(template, eccentricity=1e-5, mean_motion_rev_per_day=6.399774374412265)
    assert ogp_regime_for_elements(element) == "sgp4"
    state = ogp_propagate_teme(element, 60.0)
    assert state.error is None
    np.testing.assert_allclose(
        state.position_teme_km, [-6008.314832575238, 2687.4158971007464, 10328.585747418165], rtol=0, atol=2e-8
    )
    np.testing.assert_allclose(
        state.velocity_teme_km_s, [-3.0613787980929956, -4.784788941081969, -0.5353936465213889], rtol=0, atol=3e-12
    )
    sample = ogp_sensitivity_teme(element, 60.0)
    assert sample["reason"] == "Switch" and sample["jacobian"] is None
    np.testing.assert_array_equal(sample["state"], np.r_[state.position_teme_km, state.velocity_teme_km_s])


@pytest.fixture(params=["rust", "python", "numba"])
def propagate(request):
    if request.param == "rust":
        return ogp_propagate_teme_batch_rust
    if request.param == "python":
        return ogp_propagate_teme_batch_reference
    pytest.importorskip("numba")
    return ogp_propagate_teme_batch_accelerated


def _compare(propagate, elements, satellites):
    batch = propagate(elements, _OFFSETS)
    if propagate is ogp_propagate_teme_batch_accelerated:
        assert "numba_cpu" in batch.backend
    assert np.all(batch.success), batch.errors
    for row, (element, satellite) in enumerate(zip(elements, satellites, strict=True)):
        assert ogp_regime_for_elements(element) == {"n": "sgp4", "d": "sdp4"}[satellite.method]
        expected = [satellite.sgp4_tsince(t) for t in _OFFSETS]
        assert all(code == 0 for code, _, _ in expected)
        np.testing.assert_allclose(batch.position_teme_km[row], [r for _, r, _ in expected], rtol=0, atol=2e-8)
        np.testing.assert_allclose(batch.velocity_teme_km_s[row], [v for _, _, v in expected], rtol=0, atol=3e-12)


@pytest.mark.parametrize(
    ("eccentricity", "motion"),
    [
        (0.00001, 6.399774374412265),  # 225 min, near side
        (0.005, 6.399774365951671),  # 225 min, deep side
        (0.0030035, 16.1234926551306),  # 220 km, simplified drag
        (0.005, 16.075093341713405),  # 220 km, full drag
    ],
)
def test_fitted_mean_motion_and_adjacent_floats_match_vallado(propagate, eccentricity, motion):
    api = pytest.importorskip("sgp4.api")
    # Fitted elements have finer resolution than an eight-decimal TLE.
    template = parse_tle_lines(_LINE1, _LINE2, require_checksum=True)
    motions = [math.nextafter(motion, -math.inf), motion, math.nextafter(motion, math.inf)]
    elements = [replace(template, eccentricity=eccentricity, mean_motion_rev_per_day=n) for n in motions]
    _compare(propagate, elements, [_vallado_numeric(api, element) for element in elements])


@pytest.mark.parametrize(("km", "lower"), [(98, 1658116663), (156, 1636092041), (220, 1612349265)])
def test_perigee_switches_bracketed_by_one_tle_digit(propagate, km, lower):
    api = pytest.importorskip("sgp4.api")
    lines = [with_tle_checksum(_LINE2.replace("15.56387291", f"{n / 1e8:.8f}")) for n in (lower, lower + 1)]
    satellites = [api.Satrec.twoline2rv(_LINE1, line, api.WGS72) for line in lines]
    heights = [sat.altp * sat.radiusearthkm for sat in satellites]
    assert heights[0] > km > heights[1]
    elements = [parse_tle_lines(_LINE1, line, require_checksum=True) for line in lines]
    _compare(propagate, elements, satellites)


@pytest.mark.parametrize("digits", [10, 1000], ids=["eccentricity_floor", "drag_cutoff"])
def test_near_circular_switches_match_vallado(propagate, digits):
    api = pytest.importorskip("sgp4.api")
    lines = [with_tle_checksum(_LINE2.replace("0030035", f"{digits + step:07d}")) for step in (-1, 0, 1)]
    satellites = [api.Satrec.twoline2rv(_LINE1, line, api.WGS72) for line in lines]
    elements = [parse_tle_lines(_LINE1, line, require_checksum=True) for line in lines]
    _compare(propagate, elements, satellites)


def test_eccentric_period_switch_keeps_reference_and_metadata_on_native_branch():
    # The split sqrt/multiply evaluation rounded the fitted period below
    # 225 minutes on Apple Silicon, changing the 60-minute position by 6 km.
    # Compare each adjacent input separately, without assuming a rounded
    # period at an exact threshold is portable across math libraries.
    template = parse_tle_lines(_LINE1, _LINE2, require_checksum=True)
    motion = 6.403714191906555
    for n in (math.nextafter(motion, 0.0), motion, math.nextafter(motion, math.inf)):
        element = replace(template, eccentricity=0.41153, inclination_deg=2.34, mean_motion_rev_per_day=n)
        native = ogp_propagate_teme(element, 60.0)
        reference = ogp_propagate_teme(element, 60.0, backend="python")
        assert reference.error is native.error is None
        trace = ogp_sensitivity_teme(element, 60.0)["trace"]
        assert ogp_regime_for_elements(element) == ("sdp4" if trace.get("resonance") else "sgp4")
        np.testing.assert_allclose(reference.position_teme_km, native.position_teme_km, rtol=0, atol=2e-8)
        np.testing.assert_allclose(reference.velocity_teme_km_s, native.velocity_teme_km_s, rtol=0, atol=3e-12)
