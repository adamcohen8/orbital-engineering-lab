"""Analytic moment checks for scaled UT, independent of point construction.

See Särkkä & Svensson, Bayesian Filtering and Smoothing, 2nd ed., Algorithm
8.15. Affine transforms preserve Gaussian moments exactly for every alpha.
"""

import numpy as np
import pytest

from sim.core.models import StateBelief
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.estimation.nonlinear_covariance import OELCR3BPForecastModel, forecast_unscented
from sim.estimation.orbit_ukf import OrbitUKFEstimator
from sim.rust_estimation_backend import ukf_recombine, ukf_sigma_points


def _prior():
    # The second coordinate straddles a binary exponent boundary.
    state = np.array([384400.0, 8192.0, 7000.0, 0.0, 7.5, 0.0])
    covariance = np.diag([1e-10, 1e-12, 1e-12, 1e-14, 1e-14, 1e-14])
    covariance[2, 4] = covariance[4, 2] = 5e-14
    return state, covariance


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_initial_cr3bp_forecast_keeps_prior_and_adds_only_supplied_noise(backend):
    model = OELCR3BPForecastModel(1.0, numeric_backend=backend)
    x, p = _prior()
    q = np.diag([1e-11, 0.0, 0.0, 0.0, 1e-15, 0.0])
    result = forecast_unscented(model, x, p, [0.0], alpha=1e-3, process_noise=q)
    np.testing.assert_array_equal(result.means[0], x)
    np.testing.assert_array_equal(result.covariances[0], p + q)


def test_native_affine_projection_with_signed_weights_and_correlated_noise():
    x, p = _prior()
    points, wm, wc = ukf_sigma_points(x, p, alpha=1e-3, beta=2.0, kappa=0.0)
    # Signed coordinate selection avoids rounding in the transform itself.
    transform = np.eye(6)[[1, 0, 4, 2]] * np.array([-1.0, 1.0, 1.0, -1.0])[:, None]
    q = np.diag([2e-12, 1e-11, 1e-14, 1e-12])
    q[0, 1] = q[1, 0] = 3e-13
    mean, cov = ukf_recombine(points @ transform.T, wm, wc, q)
    np.testing.assert_array_equal(mean, transform @ x)
    # A representable displacement is rounded by up to half an outward ulp.
    radius = np.sqrt(6.0) * 1e-3
    error = np.spacing(np.abs(x)) / (radius * np.sqrt(np.diag(p)))
    np.testing.assert_allclose(cov, transform @ p @ transform.T + q, rtol=2 * error.max(), atol=0.0)


def test_native_quadratic_matches_univariate_gaussian_fourth_moment():
    # In one dimension beta=2 and kappa=0 recover Var(X^2)=2p^2+4m^2p.
    m, p = 3.0, 4.0
    points, wm, wc = ukf_sigma_points([m], [[p]], alpha=0.25, beta=2.0, kappa=0.0)
    mean, cov = ukf_recombine(points**2, wm, wc, [[0.5]])
    np.testing.assert_array_equal(mean, [p + m**2])
    np.testing.assert_array_equal(cov, [[2 * p**2 + 4 * m**2 * p + 0.5]])


def test_native_custom_nonunit_weights_retain_weighted_sum():
    mean, _ = ukf_recombine([[4.0], [2.0]], [0.25, 0.25], [0.5, 0.5], [[0.0]])
    np.testing.assert_array_equal(mean, [1.5])
    # A norm-based roundoff tolerance can exceed unity for signed weights.
    mean, cov = ukf_recombine([[4.0], [4.0]], [2e15, -2e15], [0.5, 0.5], [[0.0]])
    np.testing.assert_array_equal(mean, [0.0])
    np.testing.assert_array_equal(cov, [[16.0]])


class _Identity:
    def propagate(self, *, x_eci, **kwargs):
        return x_eci.copy()


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ukf_identity_has_no_artificial_curvature_at_power_of_two(backend):
    x, p = _prior()
    estimator = OrbitUKFEstimator(
        _Identity(), OrbitContext(398600.4418, 100.0), 1.0, np.zeros(6), np.ones(6),
        numeric_backend=backend,
    )
    result = estimator.update(StateBelief(x, p, 0.0), None, 1.0)
    np.testing.assert_array_equal(result.state, x)
    # At 8192 km the half-ulp of the outward displacement is 9.1e-13 km.
    assert result.covariance[1, 1] == pytest.approx(p[1, 1], rel=8e-4, abs=0.0)


def test_filter_keeps_native_inputs_centered_for_older_wheels(monkeypatch):
    from sim.estimation import orbit_ukf

    class _UncenteredBackend:
        @staticmethod
        def ukf_recombine(samples, wm, wc, noise):
            np.testing.assert_array_equal(samples[0], np.zeros(6))
            return ukf_recombine(samples, wm, wc, noise)

    monkeypatch.setattr(orbit_ukf, "_load_rust_estimation_backend", lambda: _UncenteredBackend)
    x, p = _prior()
    points, wm, wc = ukf_sigma_points(np.zeros(6), p, alpha=1e-3, beta=2.0, kappa=0.0)
    mean, _ = orbit_ukf._recombine_sigma_points(points + x, wm, wc, np.zeros_like(p), numeric_backend="rust")
    assert mean[0] == x[0]


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_live_ukf_rejects_unresolved_positive_variance_before_prediction(backend):
    # At GEO the scaled 1 mm displacement rounds to zero for this alpha.
    x = np.array([42164.0, 0.0, 0.0, 0.0, 3.0, 0.0])
    p = np.diag([1e-12] * 3 + [1e-14] * 3)
    estimator = OrbitUKFEstimator(
        _Identity(), OrbitContext(398600.4418, 100.0), 1.0, np.zeros(6), np.ones(6),
        numeric_backend=backend, alpha=1e-6,
    )
    belief = StateBelief(x, p, 0.0)
    np.testing.assert_array_equal(estimator.update(belief, None, 0.0).covariance, p)
    with pytest.raises(ValueError, match="cannot resolve this covariance"):
        estimator.update(belief, None, 1.0)
    p[0, 0] = 0.0
    assert estimator.update(StateBelief(x, p, 0.0), None, 1.0).covariance[0, 0] == 0.0
