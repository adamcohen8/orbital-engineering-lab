"""Independent Kepler-flow checks of short RIC coasts and signed multi-turn arcs."""

import numpy as np
import pytest
from scipy.linalg import expm

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2 as MU
from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics
from sim.estimation.relative_th_ekf import (
    ya_closed_form_propagate_relative_state_and_stm,
    ya_closed_form_transition_matrix,
    ya_normalized_state_transition_matrix,
)


def _chief(e, anomaly=2.1):
    # Specify eccentric anomaly on an inclined retrograde ellipse.
    a = 6900.0 / (1.0 - e)
    c, s, eta = np.cos(anomaly), np.sin(anomaly), np.sqrt(1.0 - e**2)
    p, q = np.array([1.0, 0, 0]), np.array([0, -0.6, 0.8])
    pos = a * ((c - e) * p + eta * s * q)
    vel = np.sqrt(MU / a) * (-s * p + eta * c * q) / (1.0 - e * c)
    return np.r_[pos, vel]


def _transport(chief):
    r, v = chief[:3], chief[3:]
    normal = np.cross(r, v)
    radial, cross = r / np.linalg.norm(r), normal / np.linalg.norm(normal)
    axes = np.column_stack((radial, np.cross(cross, radial), cross))
    rate = np.cross(normal / (r @ r), axes.T).T
    return np.block([[axes, np.zeros((3, 3))], [rate, axes]])


def _kepler_reference(chief, delta):
    """Differentiate inertial Lagrange f,g at fixed flight time by complex step.

    Specify the chief's eccentric-anomaly increment delta, including full
    revolutions. Implicitly differentiate Kepler's time equation to get
    the corresponding increment for each infinitesimal Cartesian offset.
    All dot products here are bilinear to preserve the imaginary tangent.
    """
    step = 1e-24
    states = chief[:, None] + 1j * step * _transport(chief)
    r, v = states[:3], states[3:]
    r0 = np.sqrt((r * r).sum(axis=0))
    a = 1.0 / (2.0 / r0 - (v * v).sum(axis=0) / MU)
    n = np.sqrt(MU / a**3)
    # Write 1 - e cos(E0) directly as r0/a at a near-parabolic periapsis.
    es = (r * v).sum(axis=0) / np.sqrt(MU * a)
    one_minus_cos = 2.0 * np.sin(delta / 2.0) ** 2
    remainder = delta - np.sin(delta)
    if abs(delta) < 0.01:
        # Avoid cancellation in the flight time at small anomaly increments.
        remainder = delta**3 * (1.0 / 6.0 - delta**2 / 120.0 + delta**4 / 5040.0)
    elapsed = remainder + (r0 / a) * np.sin(delta) + es * one_minus_cos
    dt = float(elapsed[0].real / n[0].real)
    slope = (one_minus_cos + (r0 / a) * np.cos(delta) + es * np.sin(delta)).real
    d = delta - 1j * (elapsed - n * dt).imag / slope
    offset = a * (2.0 * np.sin(d / 2.0) ** 2)
    g = dt - (remainder + 1j * one_minus_cos * d.imag) / n
    final_r = (1.0 - offset / r0) * r + g * v
    r1 = np.sqrt((final_r * final_r).sum(axis=0))
    final_v = -np.sqrt(MU * a) * np.sin(d) / (r0 * r1) * r + (1.0 - offset / r1) * v
    final = np.vstack((final_r, final_v))
    end = final[:, 0].real.copy()
    return dt, end, np.linalg.solve(_transport(end), final.imag / step)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("ecc", [0.0, 0.65, 0.99, 0.99999])
def test_ya_zero_time_is_exact_identity_after_validation(backend, ecc):
    chief = _chief(ecc)
    initial = np.array([0.1, -0.2, 0.3, -1e-4, 2e-4, 3e-4])
    state, phi = ya_closed_form_propagate_relative_state_and_stm(initial, -0.0, chief, numeric_backend=backend)
    np.testing.assert_array_equal(phi, np.eye(6))
    np.testing.assert_array_equal(state, initial)
    np.testing.assert_array_equal(ya_normalized_state_transition_matrix(0.0, chief, chief), np.eye(6))


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ya_zero_time_rejects_unbound_chief(backend):
    chief = np.array([7000.0, 0, 0, 0, 12.0, 0])
    with pytest.raises(ValueError, match="elliptical"):
        ya_closed_form_transition_matrix(0.0, chief, chief, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize(
    "ecc,anomaly,delta",
    [
        (0.0, 2.1, 1e-10),
        (0.9, 0.0, -3e-4),
        (0.99, -0.2, 1e-4),
        (0.999, 0.01, 3e-5),
        (0.65, 2.1, -0.001),
        (0.99, 2.1, 1e-9),
        (0.99999, 2.1, -1e-13),
        # Just outside the original short-arc switch near apoapsis, the
        # two-basis product can even reverse the sign of Phi[I, dR].
        (0.99999, 3.14, 0.0015),
        (0.99999, np.pi, -0.01),
        (0.99999, np.pi, 0.05),
        (0.99, np.pi, 0.0015),
        (0.58, 2.1, 4.0 * np.pi + 1.2),
        (0.67, 2.1, -6.0 * np.pi - 2.3),
    ],
)
def test_ya_against_cartesian_kepler_flow(backend, ecc, anomaly, delta):
    chief = _chief(ecc, anomaly)
    dt, end, expected = _kepler_reference(chief, delta)
    actual = ya_closed_form_transition_matrix(dt, chief, end, numeric_backend=backend)
    # Scale velocities by the local dynamical time, or the actual flight
    # time on short arcs so even a microsecond drift is O(1).
    local_time = np.sqrt(np.linalg.norm(chief[:3]) ** 3 / MU)
    scales = np.array([1.0] * 3 + [min(abs(dt), local_time)] * 3)
    units = scales[:, None] / scales
    np.testing.assert_allclose(actual * units, expected * units, atol=5e-13, rtol=5e-13)
    if abs(dt) < 10.0:
        # Exercise the implicit endpoint and packed state-and-STM entry too.
        initial = np.array([0.1, -0.2, 0.3, -1e-4, 2e-4, 3e-4])
        state, phi = ya_closed_form_propagate_relative_state_and_stm(initial, dt, chief, numeric_backend=backend)
        np.testing.assert_allclose(phi * units, expected * units, atol=5e-13, rtol=5e-13)
        np.testing.assert_allclose(state, expected @ initial, atol=5e-15, rtol=5e-13)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("angle", [1e-9, 1e-6, 1 / 1024, 2.3])
def test_hcw_retains_short_arc_couplings(backend, angle):
    # Unit mean motion and dimensionless time keep the circular generator
    # well scaled. Check each nonzero term, even the cubic in-track drift.
    generator = np.zeros((6, 6))
    generator[:3, 3:] = np.eye(3)
    generator[3, 0], generator[3, 4] = 3.0, 2.0
    generator[4, 3], generator[5, 2] = -2.0, -1.0
    expected = expm(angle * generator)
    n = 0.001
    actual = RelativeLinearDynamics.hcw(n, numeric_backend=backend).state_transition_matrix(angle / n)
    units = np.array([1.0] * 3 + [n] * 3)
    np.testing.assert_allclose(actual * units / units[:, None], expected, atol=0.0, rtol=1e-13)
