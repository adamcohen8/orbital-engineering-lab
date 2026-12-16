"""Regression checks on the joint state/force calibration update."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from sim.estimation.arc_calibration import calibrate_arc
from sim.estimation.arc_process_noise import integrated_acceleration_covariance


def test_joint_prior_matches_direct_conditional_and_marginal_likelihood():
    h = np.array([[1.0, 2.0, 0.0], [0.5, 1.3, 0.0]])
    prior = np.array([[2.0, 0.1, 0.0], [0.1, 2.0, 1.0], [0.0, 1.0, 1.0]])
    noise = np.array([[0.4, -0.03], [-0.03, 0.1]])
    mean = np.array([1.0, 0.0, 0.0])
    y = np.array([4.0, 1.0])
    nominal = np.array([8.0, 9.0, 10.0])
    fit = calibrate_arc(("x", "a0", "a1"), nominal, mean, prior, y, h @ nominal, h, noise_covariance=noise)
    innovation = noise + h @ prior @ h.T
    gain = np.linalg.solve(innovation, h @ prior).T
    expected = mean + gain @ (y - h @ mean)
    np.testing.assert_allclose(fit.values, expected)
    np.testing.assert_allclose(fit.covariance, prior - gain @ h @ prior)
    np.testing.assert_allclose(fit.residual, y - h @ expected)
    assert fit.negative_log_likelihood == pytest.approx(-multivariate_normal.logpdf(y, h @ mean, innovation))
    assert 0 < fit.effective_parameters < 2
    assert fit.values[2] != 0
    assert fit.data_rank == 2 and fit.prior_rank == 3
    g = np.array([[1, 0, 4.0], [1, 2, 3.0]])
    f, c = fit.predict(g @ nominal, g, noise_covariance=noise)
    np.testing.assert_allclose(f, g @ expected)
    np.testing.assert_allclose(c, g @ fit.covariance @ g.T + noise)
    assert not fit.values.flags.writeable


def test_tied_priors_fixed_values_and_native_units():
    # One force is fixed. A common source ties a position and acceleration.
    names = ["x", "a", "scale"]
    v = np.array([0.0, 0.0, 1.0])
    common = np.array([1.0e4, 1.0e-12, 0.0])
    h = np.array([[1.0e-4, 1.0e12, 2.0]])
    fit = calibrate_arc(names, v, v, np.outer(common, common), [4.0], [2.0], h, sigma=1.0)
    np.testing.assert_allclose(fit.values, v + 0.8 * common)
    np.testing.assert_allclose(fit.covariance, 0.2 * np.outer(common, common))
    assert fit.prior_rank == 1
    fixed = calibrate_arc(names, v, v, np.zeros((3, 3)), [4.0], [2.0], h, sigma=[1.0])
    np.testing.assert_array_equal(fixed.values, v)
    np.testing.assert_array_equal(fixed.covariance, np.zeros((3, 3)))


def test_future_acceleration_uncertainty_survives_conditioning():
    # For independent intervals the second acceleration stays at the prior,
    # even when the first is constrained to high precision.
    joint = integrated_acceleration_covariance([0, 10, 20], np.eye(3) * 1.0e-14, 0.0)
    p = joint[:, :, 1, 1]
    fit = calibrate_arc(("T0", "T1"), [0.0, 0.0], [0.0, 0.0], p, [1.0e-8], [0.0], [[1.0, 0.0]], sigma=1.0e-11)
    assert fit.covariance[1, 1] == pytest.approx(p[1, 1], abs=1e-27)
    assert fit.covariance[0, 0] < 1.1e-22
    assert fit.values[1] == 0.0
    assert fit.data_rank == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(names=["x", "x"]),
        dict(linearization=[1]),
        dict(prior_mean=[np.inf, 1.0]),
        dict(design=[[1.0]]),
        dict(prior_covariance=[[1.0, 2.0], [2.0, 1.0]]),
        dict(sigma=0.0),
        dict(sigma=None),
        dict(noise_covariance=[[2.0]]),
        dict(sigma=None, noise_covariance=[[0.0]]),
        dict(computed=[]),
    ],
)
def test_bad_inputs_fail_closed(change):
    kwargs = dict(
        names=["a", "b"],
        linearization=[0.0, 1.0],
        prior_mean=[0.0, 1.0],
        prior_covariance=np.eye(2),
        observed=[1.0],
        computed=[0.0],
        design=[[1.0, 2.0]],
        sigma=1.0,
    )
    with pytest.raises(ValueError):
        calibrate_arc(**{**kwargs, **change})
