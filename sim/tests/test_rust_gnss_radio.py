"""Parity and admission checks for native GNSS/radio arithmetic owners."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

import sim.rust_gnss_backend as gnss_backend
import sim.rust_radio_backend as radio_backend
from sim.estimation.gnss_measurements import ionosphere_free
from sim.estimation.radiometric import predict_radio
from sim.rust_gnss_backend import ionosphere_free_batch
from sim.rust_radio_backend import doppler_count


def test_gnss_ionosphere_free_and_batch_match_reference():
    values = np.array([2.1e7, 2.1e7 + 31.25], dtype="<f8")
    covariance = np.array([[4.0, 0.75], [0.75, 9.0]], dtype="<f8")
    weights = np.array([1.85, -0.85], dtype="<f8")

    expected = ionosphere_free(values, covariance, weights, numeric_backend="python")
    actual = ionosphere_free(values, covariance, weights)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2.0e-12)

    values_batch = np.vstack((values, values + [4.0, -3.0]))
    covariance_batch = np.stack((covariance, covariance + [[1.0, 0.1], [0.1, 2.0]]))
    actual_batch = ionosphere_free_batch(values_batch, covariance_batch, weights)
    expected_batch = np.array(
        [ionosphere_free(v, q, weights, numeric_backend="python") for v, q in zip(values_batch, covariance_batch)]
    )
    np.testing.assert_allclose(actual_batch, expected_batch, rtol=0.0, atol=2.0e-12)
    assert actual_batch.shape == (2, 2)


def test_gnss_admission_rejects_malformed_backend_and_covariance():
    with pytest.raises(ValueError, match="python or rust"):
        ionosphere_free([1.0, 2.0], np.eye(2), [1.0, 0.0], numeric_backend="accelerated")
    with pytest.raises(ValueError, match="positive definite"):
        ionosphere_free([1.0, 2.0], [[1.0, 1.0], [1.0, 1.0]], [1.0, 0.0])
    with pytest.raises(ValueError, match="batch dimensions"):
        ionosphere_free_batch([1.0, 2.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0])


def _radio_fixture():
    demo = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/radio_pass.py"))
    row = demo["observation"](
        30.0,
        demo["station"]("R", [1.0, 0.0, 0.0]),
        demo["station"]("R", [1.0, 0.0, 0.0]),
        count=True,
    )
    # Keep this arithmetic test independent of ECEF station rotation.
    for station in (row["link"]["receiver"], row["link"]["uplink"]):
        station["frame"] = "inertial"
        station["position_km"] = [0.0, 0.0, 0.0]
    return row


def test_radio_doppler_count_matches_reference_and_preserves_sign():
    row = _radio_fixture()

    def orbit(t):
        return np.array([2000.0 + 6.1 * t, 0.0, 0.0])

    native, native_timeline = predict_radio(row, orbit, numeric_backend="rust")
    reference, reference_timeline = predict_radio(row, orbit, numeric_backend="python")
    assert native == pytest.approx(reference, rel=0.0, abs=2.0e-10)
    keys = ("cycles", "average_hz", "reference_cycles", "motion_cycles")
    np.testing.assert_allclose(
        [native_timeline["count"][key] for key in keys],
        [reference_timeline["count"][key] for key in keys],
        rtol=0.0,
        atol=2.0e-10,
    )

    metadata = np.array(
        [
            row["link"]["turnaround_ratio"],
            row["reference_frequency_hz"],
            row["integration_interval_s"],
            native_timeline["start"]["transmitter_tag_s"],
            native_timeline["end"]["transmitter_tag_s"],
            native_timeline["start"]["indicated_elapsed_s"],
            native_timeline["end"]["indicated_elapsed_s"],
            1.0,
        ],
        dtype="<f8",
    )
    ramps = np.array(
        [
            value
            for ramp in row["signal"]["ramps"]
            for value in (ramp["start_s"], ramp["stop_s"], ramp["start_hz"], ramp["rate_hz_s"])
        ],
        dtype="<f8",
    )
    direct = doppler_count(metadata, ramps)
    np.testing.assert_allclose(
        direct,
        [native_timeline["count"][key] for key in keys],
        rtol=0.0,
        atol=2.0e-10,
    )

    opposite = copy.deepcopy(row)
    opposite["signal"]["sign"] = "reference_minus_received"
    opposite_value, opposite_timeline = predict_radio(opposite, orbit)
    assert opposite_value == pytest.approx(-native, rel=0.0, abs=2.0e-10)
    assert opposite_timeline["count"]["cycles"] == pytest.approx(
        -native_timeline["count"]["cycles"], rel=0.0, abs=2.0e-10
    )


def test_radio_admission_rejects_malformed_backend():
    row = _radio_fixture()
    with pytest.raises(ValueError, match="python or rust"):
        predict_radio(row, lambda t: np.array([2000.0, 0.0, 0.0]), numeric_backend="accelerated")
    with pytest.raises(ValueError, match=r"metadata shape \(8,\)"):
        doppler_count(np.ones(7), np.ones(4))


def test_native_adapters_fail_explicitly_when_symbols_are_missing(monkeypatch):
    monkeypatch.setattr(gnss_backend, "_extension", lambda: object())
    with pytest.raises(RuntimeError, match="gnss_ionosphere_free"):
        gnss_backend.ionosphere_free([1.0, 2.0], np.eye(2), [1.0, 0.0])

    monkeypatch.setattr(radio_backend, "_extension", lambda: object())
    with pytest.raises(RuntimeError, match="radio_doppler_count_bytes"):
        radio_backend.doppler_count(np.ones(8), np.ones(4))


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_gnss_repeated_covariance_validates_content_and_each_measurement(backend):
    values = np.array([21_000_000.25, 21_000_001.75])
    weights = np.array([1.85, -0.85])
    q = np.array([[4.0, -0.25], [-0.25, 3.0]])

    def combine():
        return ionosphere_free(values, q, weights, numeric_backend=backend)

    def expected():
        if backend == "rust":
            return gnss_backend.ionosphere_free(values, q, weights)
        return float(weights @ values), float(weights @ q @ weights)

    assert combine() == expected()
    values[0] += 2.5
    weights[1] -= 0.125
    assert combine() == expected()
    q[0, 1] = 0.5
    with pytest.raises(ValueError, match="Invalid dual-frequency covariance"):
        combine()
    q[:] = 1.0
    with pytest.raises(np.linalg.LinAlgError):
        combine()
    q[:] = [[3.0, 0.125], [0.125, 4.0]]
    assert combine() == expected()
    for pair in values, weights:
        saved = pair[0]
        pair[0] = np.inf
        with pytest.raises(ValueError, match="Invalid dual-frequency covariance"):
            combine()
        pair[0] = saved


def test_gnss_covariance_respects_current_floating_point_policy():
    q = np.array([[1.0, 1.0e308], [-1.0e308, 1.0]])
    args = ([1.0, 2.0], q, [2.0, -1.0])
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="Invalid dual-frequency covariance"):
        ionosphere_free(*args)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        ionosphere_free(*args)


def test_gnss_scalar_binding_preserves_layout_and_finite_checks():
    values = np.array([1.5, 0.0, 2.5])[::2]
    q = np.asfortranarray([[3.0, 0.25], [0.25, 4.0]])
    weights = np.array([-1.0, 2.0])[::-1]
    assert gnss_backend.ionosphere_free(values, q, weights) == (0.5, 15.0)
    for name, item in zip(("values", "covariance", "weights"), (values, q, weights), strict=True):
        saved = item.flat[-1]
        item.flat[-1] = np.nan
        with pytest.raises(ValueError, match=f"{name} must contain finite values"):
            gnss_backend.ionosphere_free(values, q, weights)
        item.flat[-1] = saved
