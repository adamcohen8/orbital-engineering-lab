"""Check numerical ONP coasts against a high-precision analytic two-body flow."""

from decimal import Decimal, localcontext
from functools import cache

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.rust_orbit_backend import propagate_history_eci
from sim.rust_targeting_backend import try_two_body_coast

# All start at periapsis with exact integer Cartesian components. For 10 km/s,
# a change of 0.00002 in mu moves e about 1e-10 across the escape boundary.
CASES = [
    pytest.param(512000.0, 10, 60000, id="two-revolutions-plus"),
    pytest.param(409600.00002, 10, 8192, id="barely-bound"),
    pytest.param(409600.0, 10, 8192, id="parabolic"),
    pytest.param(409599.99998, 10, 8192, id="barely-unbound"),
    pytest.param(409600.0, 15, 8192, id="hyperbolic"),
]


def _initial(speed):
    return np.array([8192.0, 0, 0, 0, 3 * speed / 5, 4 * speed / 5])


def _stumpff(z, order):
    # Sum (-z)^j / (order + 2j)! directly, including the z=0 limit.
    total = term = Decimal(1) / (2 if order == 2 else 6)
    for k in range(order + 2, 400, 2):
        term *= -z / (k * (k - 1))
        total += term
        if abs(term) < Decimal("1e-65"):
            return total
    raise AssertionError("Stumpff reference failed to converge")


@cache
def _reference(mu, speed, seconds):
    # B. Weber, Orbital Mechanics & Astrodynamics, universal anomaly and f,g
    # https://orbital-mechanics.space/time-since-periapsis-and-keplers-equation/universal-variables/
    # The initial radial speed is zero. Newton's derivative is the radius.
    with localcontext() as context:
        context.prec = 80
        gm = Decimal.from_float(mu)  # Exactly the binary64 input used by ONP.
        q = Decimal(8192)
        alpha = 2 / q - speed**2 / gm
        ecc = 1 - alpha * q
        target = seconds * gm.sqrt()
        chi = max(q.sqrt(), alpha * abs(target)).copy_sign(target)
        for _ in range(32):
            z = alpha * chi**2
            c = _stumpff(z, 2)
            s = _stumpff(z, 3)
            radius = q + ecc * chi**2 * c
            residual = q * chi + ecc * chi**3 * s - target
            if abs(residual) < Decimal("1e-45"):
                break
            chi -= residual / radius
        else:
            raise AssertionError("Kepler reference failed to converge")
        x = q - chi**2 * c
        y = speed * (seconds - chi**3 * s / gm.sqrt())
        vx = gm.sqrt() * chi * (z * s - 1) / radius
        vy = speed * (1 - chi**2 * c / radius)
        return np.array([x, 3 * y / 5, 4 * y / 5, vx, 3 * vy / 5, 4 * vy / 5], dtype=float)


def _check_state(actual, expected):
    # Absolute endpoint errors in km and km/s, well below the separation
    # between the two near-escape references and the exact parabola.
    assert np.linalg.norm(actual[:3] - expected[:3]) < 1e-6
    assert np.linalg.norm(actual[3:] - expected[3:]) < 2e-10


@pytest.mark.parametrize("mu,speed,seconds", CASES)
@pytest.mark.parametrize("method", ["rkf78", "dopri5"])
@pytest.mark.parametrize("backend", ["rust", "python"])
def test_adaptive_two_body_flow(backend, method, mu, speed, seconds):
    if backend == "rust":
        pytest.importorskip("oel_rust_orbit")
    propagator = OrbitPropagator(
        numeric_backend=backend, integrator=method, adaptive_atol=1e-13, adaptive_rtol=1e-13,
    )
    result = propagator.propagate(_initial(speed), seconds, 0.0, np.zeros(3), {}, OrbitContext(mu, 1.0))
    if backend == "rust":
        assert propagator.last_numeric_path == ("rust_native_zonal" if method == "rkf78" else "rust_native_force_plan")
    else:
        assert propagator.last_numeric_path == "python"
    _check_state(result, _reference(mu, speed, seconds))


@pytest.mark.parametrize("mu,speed,seconds", CASES)
@pytest.mark.parametrize("direction", [1, -1])
def test_native_rk4_history_and_targeting_coasts(direction, mu, speed, seconds):
    pytest.importorskip("oel_rust_orbit")
    initial = _initial(speed)
    expected = _reference(mu, speed, direction * seconds)
    errors = []
    for step in (4, 2):
        history = propagate_history_eci(
            initial, direction * step, seconds // step, mu, include_j2=False, command_accel_eci_km_s2=np.zeros(3),
        )
        errors.append(np.linalg.norm(history[-1, :3] - expected[:3]))
    assert 12 < errors[0] / errors[1] < 20  # fourth-order convergence
    _check_state(history[-1], expected)
    coast = try_two_body_coast(initial, step_s=direction * 2, steps=seconds // 2, mu_km3_s2=mu)
    assert coast is not None
    _check_state(coast, expected)
