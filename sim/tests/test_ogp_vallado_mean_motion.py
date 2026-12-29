"""WGS-72 OGP-SDP4 resonance cutoffs on full-precision numeric mean elements."""

import math
from dataclasses import replace

import numpy as np
import pytest

from sim.dynamics.orbit.ogp import (
    OGPSensitivities,
    _coerce_ogp_batch_times,
    ogp_propagate_teme,
    ogp_propagate_teme_batch_accelerated,
    ogp_propagate_teme_batch_reference,
    ogp_propagate_teme_batch_rust,
    ogp_sensitivity_teme,
)
from sim.dynamics.orbit.ogp_sensitivity_batch import ogp_sensitivity_teme_batch
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.rust_ogp_backend import RustOGPContext, propagate_batch

# Vallado et al. AIAA 2006-6753, SGP4-VER.TLE. Vary only mean motion,
# without rounding the synthetic inputs back to the eight TLE decimals.
_HALF = parse_tle_lines(
    "1 08195U 75081A   06176.33215444  .00000099  00000-0  11873-3 0   813",
    "2 08195  64.1586 279.0717 6877146 264.7651  20.2257  2.00491383225656",
    require_checksum=True,
)
_SYNC = parse_tle_lines(
    "1 24208U 96044A   06177.04061740 -.00000094  00000-0  10000-3 0  1600",
    "2 24208   3.8536  80.0121 0026640 311.0977  48.3000  1.00778054 36119",
    require_checksum=True,
)


def _vallado(api, el):
    sat = api.Satrec()
    # Preserve Vallado's xpdotp division. Multiplication by pi followed
    # by division by 720 can land on the opposite side of a switch.
    xpdotp = 1440.0 / math.tau
    sat.sgp4init(
        api.WGS72,
        "i",
        int(el.norad_number),
        el.epoch_jd_utc - 2433281.5,
        el.bstar,
        0.0,
        0.0,
        el.eccentricity,
        math.radians(el.argp_deg),
        math.radians(el.inclination_deg),
        math.radians(el.mean_anomaly_deg),
        el.mean_motion_rev_per_day / xpdotp,
        math.radians(el.raan_deg),
    )
    return sat


# Keep the two formerly failing controls active without validation extras.
# Values from _vallado(sgp4.api, elements).sgp4_tsince(10080), sgp4 2.27 C++.
@pytest.mark.parametrize(
    "template,motion,position,velocity",
    [
        (
            _HALF,
            2.117532213983168,
            [4435.5547937462525, 17894.74292570441, 14327.110123600929],
            [-1.8579321596909046, -0.2767386580604222, -3.8798971174897323],
        ),
        (
            _SYNC,
            1.20005626425987,
            [-27107.6423057419, -25871.17702917071, 1494.5708813713582],
            [2.2408290434289473, -2.355601519707927, -0.17798982321556028],
        ),
    ],
)
def test_upper_cutoff_nonresonant_state_and_sensitivity(template, motion, position, velocity):
    elements = replace(template, mean_motion_rev_per_day=motion)
    state = ogp_propagate_teme(elements, 10080.0)
    assert state.error is None
    np.testing.assert_allclose(state.position_teme_km, position, rtol=0, atol=2e-8)
    np.testing.assert_allclose(state.velocity_teme_km_s, velocity, rtol=0, atol=3e-12)
    sample = ogp_sensitivity_teme(elements, 10080.0)
    assert sample["trace"]["resonance"] == "NonResonant"
    assert sample["reason"] == "Switch" and sample["jacobian"] is None
    np.testing.assert_array_equal(sample["state"], np.r_[state.position_teme_km, state.velocity_teme_km_s])


@pytest.mark.parametrize(
    "template,motion",
    [
        (_HALF, 1.892960332456641),
        (_HALF, 2.117532213983168),
        (_SYNC, 0.8000218482600394),
        (_SYNC, 1.20005626425987),
    ],
)
@pytest.mark.parametrize("propagate", [ogp_propagate_teme_batch_rust, ogp_propagate_teme_batch_reference])
def test_adjacent_mean_motions_match_vallado(template, motion, propagate):
    api = pytest.importorskip("sgp4.api")
    offsets = [0.0, 720.0, 10080.0, -10080.0, -719.5, 1440.0]
    motions = [math.nextafter(motion, 0.0), motion, math.nextafter(motion, math.inf)]
    elements = [replace(template, mean_motion_rev_per_day=n) for n in motions]
    batch = propagate(elements, offsets)
    assert np.all(batch.success), batch.errors
    for index, el in enumerate(elements):
        satellite = _vallado(api, el)
        expected = [satellite.sgp4_tsince(t) for t in offsets]
        assert all(code == 0 for code, _, _ in expected)
        np.testing.assert_allclose(batch.position_teme_km[index], [r for _, r, _ in expected], rtol=0, atol=2e-8)
        np.testing.assert_allclose(batch.velocity_teme_km_s[index], [v for _, _, v in expected], rtol=0, atol=3e-12)


# The original WIND record reaches e = 0.9728298. Sample near perigee,
# plus one smooth point next to a 720-minute knot for each resonance.
_WIND = parse_tle_lines(
    "1 23333U 94071A   94305.49999999 -.00172956  26967-3  10000-3 0    15",
    "2 23333  28.7490   2.3720 9728298  30.4360   1.3500  0.07309491    70",
    require_checksum=True,
)


@pytest.mark.parametrize("elements,minutes", [(_WIND, -30.0), (_HALF, 719.5), (_SYNC, 720.5)])
def test_mean_motion_partial_against_vallado(elements, minutes):
    api = pytest.importorskip("sgp4.api")
    sample = ogp_sensitivity_teme(elements, minutes)
    assert sample["validity"] == "Smooth"
    assert sample["input_axes"][0] == "mean_motion_rev_day"
    partial = np.asarray(sample["jacobian"])[:, 0] / sample["output_scales"]

    def state(delta):
        shifted = replace(elements, mean_motion_rev_per_day=elements.mean_motion_rev_per_day + delta)
        code, r, v = _vallado(api, shifted).sgp4_tsince(minutes)
        assert code == 0
        return np.r_[r, v] / sample["output_scales"]

    # Two successive steps and the scaled Jacobian budgets of ogp_differential_v1.
    for h in (1e-4, 1e-5):
        difference = (8 * (state(h) - state(-h)) - (state(2 * h) - state(-2 * h))) / (12 * h)
        np.testing.assert_allclose(difference, partial, rtol=1e-5, atol=1e-8)


def test_nonpositive_resonant_mean_motion_is_a_sparse_error():
    # Nonphysical stress variant. _vallado(sgp4.api, elements) using WGS-72
    # gives status codes 0, 2, 0, 2, 0 for these offsets in sgp4 2.27.
    elements = replace(_SYNC, eccentricity=0.9999, inclination_deg=90.0)
    times = [0.0, 2880.0, 120.0, 2880.0, -120.0]
    batch = ogp_propagate_teme_batch_rust([elements], times, workers=1)
    np.testing.assert_array_equal(batch.success[0], [True, False, True, False, True])
    for index in (1, 3):
        assert "error code 2" in batch.errors[0, index]
        np.testing.assert_array_equal(batch.position_teme_km[0, index], 0.0)
        np.testing.assert_array_equal(batch.velocity_teme_km_s[0, index], 0.0)
    for index in (0, 2, 4):
        fresh = ogp_propagate_teme(elements, times[index])
        assert fresh.error is None
        np.testing.assert_array_equal(batch.position_teme_km[0, index], fresh.position_teme_km)
        np.testing.assert_array_equal(batch.velocity_teme_km_s[0, index], fresh.velocity_teme_km_s)
    with pytest.raises(ValueError, match="error code 2"):
        ogp_sensitivity_teme(elements, 2880.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("offset", [np.timedelta64(60, "ns"), np.datetime64(60, "ns"), np.complex128(60 + 1j)])
def test_scalar_rejects_non_real_minute_offsets(backend, offset):
    state = ogp_propagate_teme(_SYNC, offset, backend=backend)
    assert "real minutes" in (state.error or "")
    np.testing.assert_array_equal(state.position_teme_km, 0.0)
    np.testing.assert_array_equal(state.velocity_teme_km_s, 0.0)


@pytest.mark.parametrize(
    "propagate",
    [ogp_propagate_teme_batch_reference, ogp_propagate_teme_batch_accelerated, ogp_propagate_teme_batch_rust],
)
@pytest.mark.parametrize("offsets", [
    np.array([0, 60], dtype="timedelta64[s]"),
    np.array([[0, 60]], dtype="datetime64[s]"),
    np.array([0.0, np.timedelta64(60, "s")], dtype=object),
    np.ma.array([0.0, 60.0], mask=[False, True]),
    [np.ma.array([0.0, 60.0], mask=[False, True])],
    np.array([0.0, 60.0 + 1.0j]),
])
def test_batch_rejects_lossy_time_casts_before_propagation(propagate, offsets):
    with pytest.raises(ValueError, match="real minutes"):
        propagate([_SYNC], offsets)


@pytest.mark.parametrize("offsets", [
    np.array(["NaT"], dtype="datetime64[s]"),
    np.array([np.array(np.datetime64("NaT", "ns"))], dtype=object),
])
def test_missing_time_cannot_become_a_finite_resonance_offset(offsets):
    # Check coercion directly. Sending a converted NaT to a resonance
    # integrator would request about 9e18 minutes of propagation.
    with pytest.raises(ValueError, match="real minutes"):
        _coerce_ogp_batch_times(offsets, object_count=1)


def test_native_context_rejects_time_units_before_cast():
    context = RustOGPContext(_SYNC)
    with pytest.raises(ValueError, match="real minutes"):
        context.propagate(np.timedelta64(60, "ns"))
    with pytest.raises(ValueError, match="real minutes"):
        context.propagate_many(np.array([60], dtype="timedelta64[s]"))
    with pytest.raises(ValueError, match="real minutes"):
        propagate_batch([_SYNC], np.array([[60]], dtype="timedelta64[s]"))
    # Valid numeric wrappers remain usable on the same context.
    offsets = np.array([np.array(60.0)], dtype=object)
    position, _, errors = context.propagate_many(offsets)
    assert errors.tolist() == [""]
    np.testing.assert_array_equal(position[0], context.propagate(60.0)[0])


def test_sensitivity_and_transport_reject_time_units():
    offset = np.timedelta64(60, "ns")
    with pytest.raises(ValueError, match="real minutes"):
        ogp_sensitivity_teme(_SYNC, offset)
    context = OGPSensitivities(_SYNC)
    covariance = context.covariance_input(np.zeros((7, 7)), source_id="zero")
    with pytest.raises(ValueError, match="real minutes"):
        context.transport(covariance, 0.0, offset)


@pytest.mark.parametrize("nested", [False, True])
def test_sensitivity_batch_preserves_mask_until_validation(nested):
    row = np.ma.array([0.0, 60.0], mask=[False, True])
    with pytest.raises(ValueError, match="real minutes"):
        ogp_sensitivity_teme_batch([_SYNC], [row] if nested else row, source_ids=["sync"])
