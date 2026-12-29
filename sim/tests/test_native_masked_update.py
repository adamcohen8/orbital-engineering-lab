"""Parity and contract tests for the native Schmidt-form EKF update."""

from __future__ import annotations

import numpy as np
import pytest

from sim import rust_sequential_backend
from sim.estimation.sequential_od import joseph_update


def _require_native_masked_update() -> None:
    try:
        extension = rust_sequential_backend._extension()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if (
        not hasattr(extension, "sequential_masked_ekf_update_bytes")
        or getattr(extension, "SEQUENTIAL_MASKED_EKF_UPDATE_VERSION", None) != 1
    ):
        pytest.skip("installed wheel lacks the native masked Schmidt update")


def _inputs(seed: int = 204):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=7)
    factor = rng.normal(size=(7, 7))
    covariance = factor @ factor.T + np.eye(7) * 0.25
    innovation = rng.normal(size=4)
    measurement_matrix = rng.normal(size=(4, 7))
    factor = rng.normal(size=(4, 4))
    measurement_covariance = factor @ factor.T + np.eye(4) * 0.1
    return state, covariance, innovation, measurement_matrix, measurement_covariance


def _reference(state, covariance, innovation, measurement_matrix, measurement_covariance, mask):
    innovation_covariance = (
        measurement_matrix @ covariance @ measurement_matrix.T + measurement_covariance
    )
    gain = np.linalg.solve(
        innovation_covariance.T,
        (covariance @ measurement_matrix.T).T,
    ).T
    gain = gain * np.asarray(mask, dtype=float)[:, None]
    nis = float(innovation @ np.linalg.solve(innovation_covariance, innovation))
    state_post, covariance_post = joseph_update(
        state,
        covariance,
        innovation,
        measurement_matrix,
        measurement_covariance,
        gain=gain,
    )
    return state_post, covariance_post, innovation_covariance, nis


def test_native_masked_update_matches_python_schmidt_joseph() -> None:
    _require_native_masked_update()
    values = _inputs()
    mask = np.array([True, False, True, False, True, True, False])
    expected_state, expected_covariance, expected_s, expected_nis = _reference(*values, mask)
    actual_state, actual_covariance, actual_y, actual_s, actual_nis = (
        rust_sequential_backend.masked_ekf_update(*values, mask)
    )

    np.testing.assert_allclose(actual_state, expected_state, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(actual_covariance, expected_covariance, rtol=2e-14, atol=2e-14)
    np.testing.assert_array_equal(actual_y, values[2])
    np.testing.assert_allclose(actual_s, expected_s, rtol=2e-14, atol=2e-14)
    assert actual_nis == pytest.approx(expected_nis, rel=2e-14, abs=2e-14)


def test_native_masked_update_all_active_keeps_estimation_owner_parity() -> None:
    _require_native_masked_update()
    from sim.rust_estimation_backend import ekf_update_innovation

    values = _inputs(205)
    mask = np.ones(values[0].size, dtype=bool)
    masked = rust_sequential_backend.masked_ekf_update(*values, mask)
    ordinary = ekf_update_innovation(*values)
    for actual, expected in zip(masked, ordinary, strict=True):
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual == expected


@pytest.mark.parametrize(
    "mask",
    [
        np.ones(7, dtype=bool),
        np.array([1, 0, 1, 0, 1, 0, 1], dtype=int),
        np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
    ],
)
def test_native_masked_update_accepts_binary_mask_representations(mask) -> None:
    _require_native_masked_update()
    values = _inputs()
    if mask.size == values[0].size:
        result = rust_sequential_backend.masked_ekf_update(*values, mask)
        assert all(np.all(np.isfinite(item)) for item in result[:4])


@pytest.mark.parametrize(
    "mask",
    [
        np.array([1, 2, 0, 1, 0, 1, 0]),
        np.array([1, 0, 1]),
        np.array([1.0, np.nan, 0.0, 1.0, 0.0, 1.0, 0.0]),
    ],
)
def test_native_masked_update_rejects_invalid_masks(mask) -> None:
    _require_native_masked_update()
    with pytest.raises(ValueError, match="update_mask"):
        rust_sequential_backend.masked_ekf_update(*_inputs(), mask)
