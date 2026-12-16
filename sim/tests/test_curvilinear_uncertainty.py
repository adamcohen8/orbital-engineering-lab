"""Geometry, first-order transport, and refusal to score wrapped distributions."""

import numpy as np
import pytest

from sim.estimation.curvilinear_uncertainty import curvilinear_forecast_error

CHIEF = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])


def test_phase_shift_is_arc_length_with_zero_rotating_rate():
    angle = 0.01
    c, s = np.cos(angle), np.sin(angle)
    target = np.kron(np.eye(2), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])) @ CHIEF
    error, cov = curvilinear_forecast_error(CHIEF, target, np.eye(6))
    np.testing.assert_allclose(error, [0, -70, 0, 0, 0, 0], atol=2e-12)
    assert cov[0, 4] == pytest.approx(-7.5 / 7000)
    assert cov[1, 3] == pytest.approx(7.5 / 7000)


def test_projection_matches_centered_finite_differences():
    rng = np.random.default_rng(1234)
    root = rng.standard_normal((6, 6)) * np.array([1.0, 1.0, 1.0, 0.001, 0.001, 0.001])[:, None]
    c = root @ root.T
    estimate = np.array([5100.0, 4200.0, 250.0, -6.0, 5.0, 1.0])

    def diff(offset):
        return curvilinear_forecast_error(estimate, estimate + offset, c)[0]

    h = 1e-3
    j = np.column_stack([(diff(d) - diff(-d)) / (2 * h) for d in np.eye(6) * h])
    _, projected = curvilinear_forecast_error(estimate, estimate, c)
    np.testing.assert_allclose(projected, j @ c @ j.T, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("target,scale", [(-CHIEF, 1), (CHIEF, 1e8), (CHIEF, 0)])
def test_chart_domain(target, scale):
    with pytest.raises(ValueError):
        curvilinear_forecast_error(CHIEF, target, np.eye(6) * scale)
