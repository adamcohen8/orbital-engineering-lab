"""Exact binary shadow classification near grazing cylindrical SRP rays."""

from fractions import Fraction

import numpy as np
import pytest

from sim.acceleration.kernels.srp import srp_acceleration_kernel
from sim.dynamics.orbit.accelerations import OrbitContext, accel_srp
from sim.dynamics.orbit.eclipse import srp_shadow_factor
from sim.dynamics.orbit.propagator import OrbitPropagator, srp_plugin
from sim.dynamics.orbit.rust_force_plan import make_plan
from sim.rust_environment_backend import try_srp_acceleration

_EARTH = 6378.137
_SUN = 695700.0
_AU = 149597870.7
_PRESSURE = 1361.0 / 299792458.0


def _sunlit(r, sun):
    """Intersect the forward ray r + t*sun with the open Earth sphere.

    The exact quadratic discriminant uses the binary input coordinates.
    A tangent ray has zero discriminant and stays illuminated.
    """
    p = list(map(Fraction, r.tolist()))
    s = list(map(Fraction, sun.tolist()))
    a = sum(x * x for x in s)
    b = 2 * sum(x * y for x, y in zip(p, s))
    c = sum(x * x for x in p) - Fraction(_EARTH) ** 2
    assert c > 0
    return b >= 0 or b * b <= 4 * a * c


@pytest.mark.parametrize("route", ["python", "kernel", "rust", "rust_plan"])
@pytest.mark.parametrize("axial_km", [-384400.0, -1500000.0, 384400.0])
@pytest.mark.parametrize("offset_km,tilted", [(-1e-8, False), (0.0, False), (1e-8, False),
                                             (-1e-8, True), (1e-8, True)])
def test_cylindrical_shadow_contacts(route, axial_km, offset_km, tilted):
    axis = np.array([3.0, 4.0, 12.0]) / 13 if tilted else np.array([1.0, 0.0, 0.0])
    normal = np.array([-4.0, 3.0, 0.0]) / 5 if tilted else np.array([0.0, 1.0, 0.0])
    r = axial_km * axis + (_EARTH + offset_km) * normal
    sun = _AU * axis
    env = {"sun_pos_eci_km": sun, "srp_shadow_model": "cylindrical"}
    lit = _sunlit(r, sun)
    assert lit == (axial_km > 0 or offset_km >= 0)
    ctx = OrbitContext(398600.4415, mass_kg=4.0, area_m2=32.0, cr=1.5)
    rho = sun - r
    full = _PRESSURE * (_AU / np.linalg.norm(rho)) ** 2 * ctx.cr * ctx.area_m2 / ctx.mass_kg / 1000
    expected = -full * lit * rho / np.linalg.norm(rho)
    if route == "python":
        assert srp_shadow_factor(r, 0.0, env) == float(lit)
        actual = accel_srp(r, ctx.mass_kg, ctx.area_m2, ctx.cr, 0.0, env)
    elif route == "kernel":
        actual = srp_acceleration_kernel(r, sun, ctx.mass_kg, ctx.area_m2, ctx.cr, _PRESSURE, _AU, _EARTH, _SUN, 1)
    elif route == "rust":
        actual = try_srp_acceleration(
            r, sun, mass_kg=ctx.mass_kg, area_m2=ctx.area_m2, reflectivity=ctx.cr,
            pressure_pa=_PRESSURE, au_km=_AU, earth_radius_km=_EARTH, sun_radius_km=_SUN, shadow_model=1,
        )
        assert actual is not None
    else:
        prop = OrbitPropagator(numeric_backend="rust", plugins=[srp_plugin])
        state = np.r_[r, 0.0, 0.1, 0.0]
        *_, stage, context = make_plan(prop, state, 0.0, env, ctx)
        actual = context.acceleration(state.tolist(), stage(0.0, state), [0.0] * 3)
        expected -= ctx.mu_km3_s2 * r / np.linalg.norm(r) ** 3
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14 * full)
