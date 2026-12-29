"""Finite-disc SRP at contact and at the tip of the spherical umbra.

These checks verify the apparent-circle model, including the oblate model's
chosen limb plane. They do not model atmospheric refraction or limb darkening.
"""

import math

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
_CTX = OrbitContext(398600.4415, mass_kg=4.0, area_m2=32.0, cr=1.5)
# A few ulps in an order-one angle can shift the limb by ~1e-13 solar radii.
_FRACTION_ATOL = 1e-12


def _contact_fraction(radius_ratio, depth, outer):
    """Integrate the common chord swept out from tangency in solar radii.

    The center separation changes by du and the overlap area by chord * du.
    At penetration u, q is the distance from the closest solar limb to the
    chord. Substitution u = depth * t**2 resolves the square-root endpoint.
    This avoids inverse trigonometry and subtraction of circular sectors.
    """
    if depth <= 0:
        return float(outer)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = (nodes + 1) / 2
    u = depth * t**2
    side = 1 if outer else -1
    separation = radius_ratio + side * (1 - u)
    q = u * (2 * radius_ratio - side * u) / (2 * separation)
    chord = 2 * np.sqrt(q * (2 - q))
    swept = depth * np.dot(weights, t * chord) / math.pi
    return 1 - swept if outer else swept


def _check_srp(radius, distance, angle, expected, model, axis):
    r = np.array([-radius, 0.0, 0.0])
    ray = np.array([math.cos(angle), 0.0, 0.0])
    ray[axis] = math.sin(angle)
    sun = r + distance * ray
    env = {"sun_pos_eci_km": sun, "srp_shadow_model": model}
    factor = srp_shadow_factor(r, 0.0, env)
    assert factor == pytest.approx(expected, rel=0, abs=_FRACTION_ATOL)

    # Photon momentum flux, acceleration away from the Sun in km/s².
    full = _PRESSURE * (_AU / distance) ** 2 * _CTX.cr * _CTX.area_m2 / _CTX.mass_kg / 1000
    target = -full * expected * ray
    tolerance = full * _FRACTION_ATOL
    reference = accel_srp(r, _CTX.mass_kg, _CTX.area_m2, _CTX.cr, 0.0, env)
    np.testing.assert_allclose(reference, target, atol=tolerance, rtol=0)
    if model == "conical":
        compiled = srp_acceleration_kernel(
            r, sun, _CTX.mass_kg, _CTX.area_m2, _CTX.cr, _PRESSURE, _AU, _EARTH, _SUN, 2
        )
        native = try_srp_acceleration(
            r, sun, mass_kg=_CTX.mass_kg, area_m2=_CTX.area_m2, reflectivity=_CTX.cr,
            pressure_pa=_PRESSURE, au_km=_AU, earth_radius_km=_EARTH, sun_radius_km=_SUN, shadow_model=2,
        )
        assert native is not None
        for actual in (compiled, native):
            np.testing.assert_allclose(actual, target, atol=tolerance, rtol=0)

    # Native ONP adds central gravity along x. The transverse component of
    # the SRP remains observable without subtracting a large central term.
    state = np.r_[r, 0.0, 7.5, 0.0]
    prop = OrbitPropagator(numeric_backend="rust", plugins=[srp_plugin])
    *_, stage, context = make_plan(prop, state, 0.0, env, _CTX)
    actual = context.acceleration(state.tolist(), stage(0.0, state), [0.0] * 3)
    central = _CTX.mu_km3_s2 / radius**2
    assert actual[0] == pytest.approx(central + target[0], abs=tolerance + 4 * math.ulp(central), rel=0)
    np.testing.assert_allclose(actual[1:], target[1:], atol=tolerance, rtol=0)


@pytest.mark.parametrize("outer", [False, True], ids=["umbra", "sunlight"])
@pytest.mark.parametrize("depth_rad", [-1e-9, 0.0, 1e-14, 1e-10, 1e-8, 1e-6, 0.002])
@pytest.mark.parametrize("model", ["conical", "conical_ellipsoid"])
def test_grazing_srp_from_chord_quadrature(model, depth_rad, outer):
    radius, distance = 7000.0, _AU
    # From an equatorial observer the tangent to the meridional ellipse
    # has slope b / sqrt(r² - a²), with semiaxes a and b.
    polar = _EARTH * (1 - 1 / 298.257223563) if model == "conical_ellipsoid" else _EARTH
    alpha = math.atan2(polar, math.sqrt(radius**2 - _EARTH**2))
    beta = math.asin(_SUN / distance)
    angle = alpha + (1 if outer else -1) * (beta - depth_rad)
    expected = _contact_fraction(alpha / beta, depth_rad / beta, outer)
    _check_srp(radius, distance, angle, expected, model, axis=2)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-9, 1e-8, 1e-6, 0.003])
def test_equal_apparent_radii_near_umbra_tip(angle):
    # Equal circles displaced by d expose a strip with the same area as
    # the central band of width d on a single unit disc.
    distance = _AU
    radius = distance * _EARTH / _SUN
    half_width = 0.5 * angle / math.asin(_SUN / distance)
    expected = 2 / math.pi * (math.asin(half_width) + half_width * math.sqrt(1 - half_width**2))
    _check_srp(radius, distance, angle, expected, "conical", axis=1)


@pytest.mark.parametrize("distance", [0.98 * _AU, 1.02 * _AU])
def test_annular_srp_off_center_and_inverse_square(distance):
    beta = math.asin(_SUN / distance)
    radius = _EARTH / math.sin(0.75 * beta)
    _check_srp(radius, distance, 0.2 * beta, 1 - 0.75**2, "conical", axis=1)
