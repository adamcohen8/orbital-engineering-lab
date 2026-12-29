"""Earth ONP checks from Cartesian forms of the IERS Conventions (2010),
chapter 6, eq. (6.1), https://iers-conventions.obspm.fr/content/chapter6/icc6.pdf.

Synthetic normalized coefficients isolate individual terms. At t=0 with no
epoch, the simple rotation is the identity. These are acceleration checks.
"""

import math

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import OrbitPropagator, spherical_harmonics_plugin
from sim.dynamics.orbit.rust_force_plan import make_plan
from sim.dynamics.orbit.spherical_harmonics import (
    SphericalHarmonicTerm,
    accel_spherical_harmonics_terms,
    compile_spherical_harmonic_terms,
)

MU = 398600.4415
RADIUS = 6378.1363


def _perturbation(backend, position, terms):
    if backend != "rust":
        return accel_spherical_harmonics_terms(
            position, 0.0, terms, MU, RADIUS, use_acceleration=backend == "accelerated"
        )

    env = {
        "spherical_harmonics_terms": terms,
        "_compiled_spherical_harmonics_terms": compile_spherical_harmonic_terms(terms),
        "spherical_harmonics_reference_radius_km": RADIUS,
    }
    prop = OrbitPropagator(numeric_backend="rust", plugins=[spherical_harmonics_plugin])
    state = np.r_[position, 0.0, 7.5, 0.0]
    *_, stage, force = make_plan(prop, state, 0.0, env, OrbitContext(MU, 300.0))
    assert force is not None
    total = force.acceleration(state, stage(0.0, state), [0.0] * 3)
    return np.asarray(total) + MU * position / np.linalg.norm(position) ** 3


@pytest.mark.parametrize("backend", ["python", "accelerated", "rust"])
@pytest.mark.parametrize("z", [-7000.0, 7000.0])
@pytest.mark.parametrize("x,y", [
    (0.0, 0.0), (0.0, 0.699), (0.0, 0.701), (0.701, 0.0),
    (0.48, 0.64), (-0.48, 0.64), (-0.48, -0.64), (0.48, -0.64),
    (3.0, -4.0), (3200.0, 1400.0),
])
def test_order_one_gradient_across_polar_transition(backend, x, y, z):
    # Pbar_31(t) = sqrt(7/6) * 3/2 * (5t² - 1) * sqrt(1 - t²).
    # At |z|=7000 km, the former asin branch began at about 0.7 km
    # transverse distance. Differentiate U31 = K * q * w / r^7 directly.
    p = np.array([x, y, z])
    r = np.linalg.norm(p)
    c, s = 2.0e-6, -1.5e-6
    q = 4 * z**2 - x**2 - y**2
    w = c * x + s * y
    k = 1.5 * math.sqrt(7 / 6) * MU * RADIUS**3
    expected = k / r**7 * (
        np.array([-2 * x, -2 * y, 8 * z]) * w + q * np.array([c, s, 0.0]) - 7 * q * w * p / r**2
    )
    actual = _perturbation(backend, p, [SphericalHarmonicTerm(3, 1, c, s, normalized=True)])
    # Allow a few ulps of the removed ~0.008 km/s² central acceleration.
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-17)


@pytest.mark.parametrize("backend", ["python", "accelerated", "rust"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_degree_70_gradient_at_the_poles(backend, sign):
    # P_n(1) = 1, P'_n(1) = n(n+1)/2. Only m=1 has a transverse
    # derivative. Degree 70 has even parity, so its gradient is odd.
    n, r = 70, 6600.0
    c0, c1, s1 = 1.2e-8, -2e-8, 1.5e-8
    terms = [
        SphericalHarmonicTerm(n, 0, c0, normalized=True),
        SphericalHarmonicTerm(n, 1, c1, s1, normalized=True),
        SphericalHarmonicTerm(n, n, 2.0e-8, -1.0e-8, normalized=True),
    ]
    scale = sign * MU / r**2 * (RADIUS / r)**n * math.sqrt(2 * n + 1)
    transverse = math.sqrt(n * (n + 1) / 2)
    expected = scale * np.array([transverse * c1, transverse * s1, -(n + 1) * c0])
    actual = _perturbation(backend, np.array([0.0, 0.0, sign * r]), terms)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-17)


@pytest.mark.parametrize("backend", ["python", "accelerated", "rust"])
@pytest.mark.parametrize("xyz", [(6600.0, 0.0, 0.0), (-5300.0, -3900.0, 560.0)])
def test_sectoral_gradient_at_maximum_native_order(backend, xyz):
    # Pbar_nn(0) follows from P_nn(0) = (2n-1)!! without the CS phase.
    # Differentiate Re[(C-iS)(x+iy)^n] / r^(2n+1) before scaling to unit radius.
    n, c, s = 70, 2.0e-8, -1.0e-8
    p = np.array(xyz)
    r = np.linalg.norm(p)
    u = complex(p[0], p[1]) / r
    amplitude = (c - 1j * s) * u**n
    slope = n * (c - 1j * s) * u**(n - 1)
    norm = math.sqrt(2 * (2 * n + 1) * math.comb(2 * n, n) / 4**n)
    expected = MU / r**2 * (RADIUS / r)**n * norm * (
        np.array([slope.real, -slope.imag, 0.0]) - (2 * n + 1) * amplitude.real * p / r
    )
    actual = _perturbation(backend, p, [SphericalHarmonicTerm(n, n, c, s, normalized=True)])
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-17)
