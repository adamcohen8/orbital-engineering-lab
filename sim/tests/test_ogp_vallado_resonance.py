"""Half-day OGP-SDP4 resonance switches against Vallado's WGS-72 implementation."""

from dataclasses import replace

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import (
    ogp_propagate_teme,
    ogp_propagate_teme_batch_reference,
    ogp_propagate_teme_batch_rust,
    ogp_sensitivity_teme,
)
from sim.dynamics.orbit.tle import parse_tle_lines, with_tle_checksum

# Synthetic variants of Molniya 2-14 from SGP4-VER.TLE (AIAA 2006-6753).
# Only the eccentricity and corresponding checksum differ from case 08195.
_LINE1 = "1 08195U 75081A   06176.33215444  .00000099  00000-0  11873-3 0   813"
_LINE2 = "2 08195  64.1586 279.0717 7150000 264.7651  20.2257  2.00491383225650"


def test_g520_quadratic_includes_exact_upper_limit():
    # sgp4 2.27 Vallado C++ Satrec.twoline2rv(_LINE1, _LINE2, WGS72)
    # .sgp4_tsince(10080). Keep the regression active without validation extras.
    elements = parse_tle_lines(_LINE1, _LINE2, require_checksum=True)
    assert elements.eccentricity == 0.715
    state = ogp_propagate_teme(elements, 10080.0)
    assert state.error is None
    np.testing.assert_allclose(
        state.position_teme_km, [6427.36940044456, -17790.884102962107, 7925.891577777149], rtol=0, atol=2e-8
    )
    np.testing.assert_allclose(
        state.velocity_teme_km_s, [2.218259982259874, -1.2530834329251779, 4.168464127648105], rtol=0, atol=3e-12
    )
    sample = ogp_sensitivity_teme(elements, 10080.0)
    assert sample["trace"]["resonance"] == "HalfDay"
    assert sample["reason"] == "Switch" and sample["jacobian"] is None
    np.testing.assert_array_equal(sample["state"], np.r_[state.position_teme_km, state.velocity_teme_km_s])


@pytest.mark.parametrize("threshold", [5000000, 6500000, 7000000, 7150000])
@pytest.mark.parametrize("propagate", [ogp_propagate_teme_batch_rust, ogp_propagate_teme_batch_reference])
def test_half_day_eccentricity_switches_match_vallado(threshold, propagate):
    api = pytest.importorskip("sgp4.api")
    # Bracket each switch by one TLE digit. Reverse direction and then
    # return toward epoch so that a stale integration cursor also fails.
    offsets = [0.0, 720.0, 10080.0, -10080.0, -719.5, 1440.0]
    lines = [with_tle_checksum(_LINE2.replace("7150000", str(threshold + step))) for step in (-1, 0, 1)]
    elements = [parse_tle_lines(_LINE1, line, require_checksum=True) for line in lines]
    batch = propagate(elements, offsets)
    assert np.all(batch.success), batch.errors
    for index, line in enumerate(lines):
        satellite = api.Satrec.twoline2rv(_LINE1, line, api.WGS72)
        expected = [satellite.sgp4_tsince(t) for t in offsets]
        assert all(code == 0 for code, _, _ in expected)
        np.testing.assert_allclose(batch.position_teme_km[index], [r for _, r, _ in expected], rtol=0, atol=2e-8)
        np.testing.assert_allclose(batch.velocity_teme_km_s[index], [v for _, _, v in expected], rtol=0, atol=3e-12)


@pytest.mark.parametrize("propagate", [ogp_propagate_teme_batch_rust, ogp_propagate_teme_batch_reference])
def test_nonresonant_sdp4_overflow_does_not_count_as_success(propagate):
    # A deliberately extreme but finite offset overflows t² in secular terms.
    # This synthetic 3.5 rev/day case has no resonance integration steps.
    elements = replace(
        parse_tle_lines(_LINE1, _LINE2), mean_motion_rev_per_day=3.5, eccentricity=0.0, bstar=0.0
    )
    batch = propagate([elements], [0.0, 1e155, 1.0])
    np.testing.assert_array_equal(batch.success[0], [True, False, True])
    assert "Non-finite OGP state" in batch.errors[0, 1]
    np.testing.assert_array_equal(batch.position_teme_km[0, 1], 0.0)
    np.testing.assert_array_equal(batch.velocity_teme_km_s[0, 1], 0.0)
    assert np.all(np.isfinite(batch.position_teme_km))
    assert np.all(np.isfinite(batch.velocity_teme_km_s))


# Independent TEME states from the Vallado C++ model via sgp4 2.27, WGS-72.
@pytest.mark.parametrize(
    "line2,minutes,position,velocity",
    [
        (
            "2 08195 179.9905 250.0000 7150000 264.7651  20.2257  2.00100000225657",
            1418.0,
            [-13309.284209123658, 22778.37997405482, 0.0007111079087800652],
            [3.762295021425346, -1.0379881022791877, -7.469026735227111e-08],
        ),
        (
            "2 08195 179.9903 250.0000 7151000 264.7651  20.2257  2.00100000225656",
            1476.0,
            [7676.657590608292, 178.24549278702435, 0.01663024277562709],
            [-0.8983193826809938, -9.381706297655715, -1.7949760408715606e-05],
        ),
    ],
)
def test_deep_space_lunar_phase_near_retrograde_limit(line2, minutes, position, velocity):
    # Synthetic half-day orbits on opposite sides of the 1 + cos(i) guard.
    # dscom phase rounding is amplified by the periodic node correction.
    elements = parse_tle_lines(_LINE1, line2, require_checksum=True)
    reference = ogp_propagate_teme(elements, minutes, backend="python")
    native = ogp_propagate_teme(elements, minutes, backend="rust")
    assert reference.error is None and native.error is None
    for state in (native, reference):
        assert np.linalg.norm(state.position_teme_km - position) < 1e-3
        assert np.linalg.norm(state.velocity_teme_km_s - velocity) < 1e-6
    np.testing.assert_allclose(native.position_teme_km, reference.position_teme_km, rtol=0, atol=1e-3)
    np.testing.assert_allclose(native.velocity_teme_km_s, reference.velocity_teme_km_s, rtol=0, atol=1e-6)
    sample = ogp_sensitivity_teme(elements, minutes)
    np.testing.assert_array_equal(sample["state"], np.r_[native.position_teme_km, native.velocity_teme_km_s])
