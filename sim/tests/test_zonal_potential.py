"""Independent potential checks for the isolated Earth zonals and first-order J2 rates."""

import numpy as np
import pytest
from numpy.polynomial.legendre import legval

from sim.acceleration.kernels.orbit import j2_accel_eci, j3_accel_eci, j4_accel_eci, zonal_accel_eci
from sim.dynamics.orbit.accelerations import accel_j2, accel_j3, accel_j4
from sim.orbital_calculator import j2_secular_rates_from_elements
from sim.rust_environment_backend import try_zonal_acceleration

# Matched constants from the saved Orekit zonal cases, in km and seconds.
MU = 398600.4415
RADIUS = 6378.137
J = {2: 1.08262668e-3, 3: -2.53215306e-6, 4: -1.61098761e-6}


def _potential(degree, radius, sin_latitude):
    # TU Delft AE2104, Orbital Mechanics lecture 8, slide 13
    # https://ocw.tudelft.nl/wp-content/uploads/AE2104-Orbital-Mechanics-Slides_8.pdf
    return MU / radius * J[degree] * (RADIUS / radius) ** degree * legval(sin_latitude, [0] * degree + [1])


def _component(degree, position):
    # Negative gradient by complex step. Squaring without conjugation keeps
    # the analytic continuation of the radius, including on the polar axis.
    step = 1e-20
    points = position + 1j * step * np.eye(3)
    radii = np.sqrt(np.sum(points**2, axis=1))
    return -_potential(degree, radii, points[:, 2] / radii).imag / step


@pytest.mark.parametrize("position", [(5000, -4000, 3000), (7000, 0, 0), (0, 0, -7200), (-7125, 124, -951)])
@pytest.mark.parametrize("degree", [2, 3, 4])
def test_isolated_zonal_force_matches_potential_gradient(position, degree):
    point = np.array(position, dtype=float)
    expected = _component(degree, point)
    actual = try_zonal_acceleration(
        point, mu_km3_s2=MU, j2=J[2], j3=J[3], j4=J[4], radius_km=RADIUS, codes=[degree]
    )
    assert actual is not None
    np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=1e-21)
    python = {2: accel_j2, 3: accel_j3, 4: accel_j4}[degree]
    np.testing.assert_allclose(python(point, MU), expected, rtol=5e-14, atol=1e-21)


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_narrow_coordinates_are_widened_before_zonal_products(dtype):
    position = np.array([5001, -4000, 3000], dtype=dtype)
    point = position.astype(float)
    combined = -MU * point / np.linalg.norm(point) ** 3
    for degree, python, kernel in [(2, accel_j2, j2_accel_eci), (3, accel_j3, j3_accel_eci), (4, accel_j4, j4_accel_eci)]:
        expected = _component(degree, point)
        combined += expected
        for evaluate in (python, kernel, getattr(kernel, "py_func", kernel)):
            np.testing.assert_allclose(evaluate(position, MU), expected, rtol=5e-14, atol=1e-21)
    for evaluate in (zonal_accel_eci, getattr(zonal_accel_eci, "py_func", zonal_accel_eci)):
        np.testing.assert_allclose(evaluate(position, MU, True, True, True), combined, rtol=5e-15, atol=0)


def _mean_j2_potential(actions):
    # Delaunay momenta conjugate to mean anomaly, argument of perigee and
    # node. Average over true anomaly with dM/df = (r/a)^2 / sqrt(1-e²).
    # At fixed perigee argument 0 the weighted integrand has harmonics <= 3.
    action, momentum, axial = actions
    a = action**2 / MU
    eta = momentum / action
    e = np.sqrt(1 - eta**2)
    sin_i = np.sqrt(1 - (axial / momentum) ** 2)
    f = 2 * np.pi * np.arange(16) / 16
    r = a * eta**2 / (1 + e * np.cos(f))
    return np.mean(_potential(2, r, sin_i * np.sin(f)) * (r / a) ** 2 / eta)


@pytest.mark.parametrize("a,e,inc", [(7400, 0.05, 30), (26560, 0.73, 63.43494882292201), (11000, 0.3, 105)])
def test_first_order_j2_rates_from_averaged_hamiltonian(a, e, inc):
    # Differentiate the averaged perturbation alone, excluding Keplerian
    # mean motion. See Mean Orbital Motion of Geodetic Satellites and Its
    # Applications, p. 335, https://doi.org/10.1017/S0252921100046765
    action = np.sqrt(MU * a)
    momentum = action * np.sqrt(1 - e**2)
    actions = np.array([action, momentum, momentum * np.cos(np.deg2rad(inc))])
    step = 1e-20
    rates = [_mean_j2_potential(actions + 1j * step * axis).imag / step for axis in np.eye(3)]
    actual = j2_secular_rates_from_elements(a, e, inc)
    np.testing.assert_allclose(
        [actual.mean_anomaly_j2_rate_deg_day, actual.argument_of_perigee_rate_deg_day, actual.raan_rate_deg_day],
        np.rad2deg(rates) * 86400,
        rtol=5e-13,
        atol=1e-14,
    )
