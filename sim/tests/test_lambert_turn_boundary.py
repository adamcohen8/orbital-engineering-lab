"""Independent Kepler solutions on both sides of a complete revolution."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sim.dynamics.orbit import solve_multi_revolution_lambert
from sim.dynamics.orbit.two_body import two_body_derivative


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("offset", [-1e-5, -2e-7, 2e-7, 1e-5])
@pytest.mark.parametrize("eccentricity", [0.0, 0.25])
def test_lambert_recovers_ellipse_either_side_of_two_turns(backend, offset, eccentricity):
    # Parametrize a focus-centred ellipse by eccentric anomaly, starting
    # away from the apses to include radial as well as transverse motion.
    mu = 398600.4418
    a = 7000.0 if eccentricity == 0 else 10000.0
    n = math.sqrt(mu / a**3)
    b = a * math.sqrt(1 - eccentricity**2)
    peri = np.array([1.0, 0.0, 0.0])
    transverse = np.array([0.0, 0.8, 0.6])

    def state(anomaly):
        c, s = math.cos(anomaly), math.sin(anomaly)
        position = a * (c - eccentricity) * peri + b * s * transverse
        velocity = n * (-a * s * peri + b * c * transverse) / (1 - eccentricity * c)
        return position, velocity

    initial = 0.0 if eccentricity == 0 else 1.2
    r1, v1 = state(initial)
    r2, v2 = state(initial + offset)
    time = (2 * math.tau + offset - eccentricity * (math.sin(initial + offset) - math.sin(initial))) / n
    short = offset > 0
    result = solve_multi_revolution_lambert(
        r1, r2, time, revolutions=2 if short else 1, short_way=short, mu_km3_s2=mu, backend=backend,
    )
    lower, higher = result.branches
    assert (lower.branch, higher.branch) == ("lower_phase", "higher_phase")
    assert 0 < lower.phase_rad < higher.phase_rad < math.tau
    for branch in result.branches:
        assert branch.converged and abs(branch.residual_s) <= 1e-7
    expected = lower if short else higher
    assert expected.phase_rad == pytest.approx(offset % math.tau, rel=0, abs=5e-15)
    # The input chord is only millimetres to metres long. Endpoint
    # rounding of order eps * radius is amplified by 1 / abs(offset).
    tolerance = 16 * np.finfo(float).eps * n * a / abs(offset) + 1e-10
    np.testing.assert_allclose(expected.v1_km_s, v1, rtol=0, atol=tolerance)
    np.testing.assert_allclose(expected.v2_km_s, v2, rtol=0, atol=tolerance)

    # Even a small radial error in the inferred velocity can change the
    # period. Check the actual endpoint over two turns at the requested time.
    coast = solve_ivp(
        lambda _t, x: two_body_derivative(x, mu, np.zeros(3)),
        (0, time), np.r_[r1, expected.v1_km_s], method="DOP853", rtol=1e-13, atol=1e-14,
    )
    assert coast.success
    # 1e-7 s of allowable time error at < 10 km/s plus integration error.
    assert np.linalg.norm(coast.y[:3, -1] - r2) < 1.2e-6
    assert np.linalg.norm(coast.y[3:, -1] - expected.v2_km_s) < 1.2e-9


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_multirevolution_identical_endpoints_still_require_a_plane(backend):
    with pytest.raises(ValueError, match="noncollinear"):
        solve_multi_revolution_lambert([7000, 0, 0], [7000, 0, 0], 12000, revolutions=1, backend=backend)
