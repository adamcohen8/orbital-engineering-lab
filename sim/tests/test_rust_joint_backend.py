"""Parity and admission checks for the Rust joint-estimator adapter."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_triangular

from sim.estimation.tracking_estimator import _joseph_update, _sigma_points
from sim.rust_joint_backend import (
    ekf_update_innovation,
    ukf_recombine,
    ukf_sigma_points,
    whiten_joint_block_matrix,
    whiten_joint_blocks,
)


def test_whitening_adapter_matches_reference_for_residual_and_design():
    rng = np.random.default_rng(903)
    raw = np.tril(rng.normal(size=(5, 5)))
    raw[np.diag_indices(5)] += 4.0
    residual = rng.normal(size=5)
    design = rng.normal(size=(5, 3))
    expected_residual = solve_triangular(raw, residual, lower=True)
    expected_design = solve_triangular(raw, design, lower=True)

    residual_out, design_out = whiten_joint_block_matrix(residual, design, raw)

    np.testing.assert_allclose(residual_out, expected_residual, rtol=0.0, atol=2.0e-15)
    np.testing.assert_allclose(design_out, expected_design, rtol=0.0, atol=2.0e-15)
    np.testing.assert_allclose(
        whiten_joint_blocks([residual], [raw]), expected_residual, rtol=0.0, atol=2.0e-15
    )


def test_joint_design_whitening_reuses_one_factor_and_matches_legacy_bytes(monkeypatch):
    from sim import rust_estimation_backend as backend

    native = backend._extension()
    shared = getattr(native, "measurement_whiten_shared_columns_bytes", None)
    if shared is None:
        pytest.skip("installed wheel predates shared-factor whitening")
    lower = np.array([[1.3, 0.0, 0.0], [-0.7, 2.0, 0.0], [1.1, 0.1, 0.5]], order="F")
    residual = np.array([-0.0, 3.1, 0.25])
    design = np.arange(36.0).reshape(3, 12)[:, ::-2]
    design[0, 0] = -0.0
    with monkeypatch.context() as old:
        old.delattr(native, "measurement_whiten_shared_columns_bytes")
        expected = whiten_joint_block_matrix(residual, design, lower)

    calls = []

    def checked(values, factor, rows, dimension):
        calls.append((len(values), len(factor), rows, dimension))
        return shared(values, factor, rows, dimension)

    monkeypatch.setattr(native, "measurement_whiten_shared_columns_bytes", checked)
    actual = whiten_joint_block_matrix(residual, design, lower)
    assert calls == [(design.nbytes, lower.nbytes, 6, 3)]
    for got, wanted in zip(actual, expected, strict=True):
        assert got.flags.writeable
        assert got.shape == wanted.shape and got.strides == wanted.strides
        assert got.dtype == wanted.dtype and got.tobytes() == wanted.tobytes()
    assert not np.shares_memory(*actual)

    # A distinct last factor must use the existing per-row contract.
    factors = [lower] * 5 + [np.eye(3)]
    mixed = backend.measurement_whiten_variable_rows(design.T, factors)
    assert len(calls) == 1
    np.testing.assert_array_equal(mixed[-3:], design[:, -1])
    rng = np.random.default_rng(507)
    factor = np.tril(rng.standard_normal((29, 29))) + 4.0 * np.eye(29)
    for matrix in (np.eye(29), rng.standard_normal((29, 17))):
        baseline = backend.measurement_whiten_variable_rows(matrix.T, [factor.copy() for _ in matrix.T])
        result = backend.measurement_whiten_variable_rows(matrix.T, [factor] * matrix.shape[1])
        assert result.tobytes() == baseline.tobytes()
    with pytest.raises(ValueError, match="positive finite diagonals"):
        backend.measurement_whiten_variable_rows(design.T, [-lower] * 6)
    with pytest.raises(ValueError, match="residual block must contain only finite"):
        backend.measurement_whiten_variable_rows(design.T * np.nan, [lower] * 6)


def test_ekf_innovation_adapter_matches_joseph_reference():
    rng = np.random.default_rng(904)
    state = rng.normal(size=4)
    factor = rng.normal(size=(4, 4))
    covariance = factor @ factor.T + np.eye(4)
    measurement_matrix = rng.normal(size=(3, 4))
    noise_factor = rng.normal(size=(3, 3))
    measurement_covariance = noise_factor @ noise_factor.T + np.eye(3)
    innovation = rng.normal(size=3)

    native = ekf_update_innovation(
        state, covariance, innovation, measurement_matrix, measurement_covariance
    )
    reference = _joseph_update(
        state,
        covariance,
        innovation,
        measurement_matrix,
        measurement_covariance,
        numeric_backend="python",
    )

    np.testing.assert_allclose(native[0], reference[0], rtol=0.0, atol=2.0e-13)
    np.testing.assert_allclose(native[1], reference[1], rtol=0.0, atol=2.0e-13)
    np.testing.assert_array_equal(native[2], innovation)
    np.testing.assert_allclose(native[3], reference[2], rtol=0.0, atol=2.0e-13)
    expected_nis = innovation @ np.linalg.solve(reference[2], innovation)
    np.testing.assert_allclose(native[4], expected_nis, rtol=0.0, atol=2.0e-13)


def test_ukf_native_sigma_points_recombine_and_reference_selection():
    rng = np.random.default_rng(905)
    state = rng.normal(size=4)
    factor = rng.normal(size=(4, 4))
    covariance = factor @ factor.T + np.eye(4)
    alpha, beta, kappa = 0.1, 2.0, 0.0
    native = ukf_sigma_points(state, covariance, alpha=alpha, beta=beta, kappa=kappa)
    reference = _sigma_points(state, covariance, alpha, beta, kappa, numeric_backend="python")

    # Sigma-point orientation is an implementation detail (the native owner
    # uses a lower Cholesky factor while the reference uses an eigensystem),
    # but both sets must carry the same weights and reconstruct their own
    # supplied covariance.
    np.testing.assert_array_equal(native[1], reference[1])
    np.testing.assert_array_equal(native[2], reference[2])
    mean, reconstructed = ukf_recombine(native[0], native[1], native[2], np.zeros_like(covariance))
    np.testing.assert_allclose(mean, state, rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(reconstructed, covariance, rtol=2.0e-12, atol=2.0e-12)


def test_ukf_recombine_nonlinear_transform_matches_independent_moments():
    points, wm, wc = _sigma_points(
        np.array([1.0, -2.0, 0.5]), np.diag([1.0, 2.0, 3.0]), 0.5, 2.0, 0.0, numeric_backend="python"
    )
    # A nonlinear projection moves the central point away from the mean,
    # making the distinction between the two central weights observable.
    projected = np.column_stack((points[:, 0] ** 2, points[:, 1] ** 2 + points[:, 2]))
    noise = np.array([[0.1, -0.03], [-0.03, 0.2]])
    expected_mean = wm @ projected
    centered = projected - expected_mean
    expected_covariance = centered.T @ np.diag(wc) @ centered + noise

    mean, covariance = ukf_recombine(projected, wm, wc, noise)
    np.testing.assert_allclose(mean, expected_mean, rtol=0.0, atol=2e-13)
    np.testing.assert_allclose(covariance, expected_covariance, rtol=0.0, atol=2e-13)


def test_joint_adapter_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="one row per residual"):
        whiten_joint_block_matrix([1.0, 2.0], np.ones((1, 2)), np.eye(2))
