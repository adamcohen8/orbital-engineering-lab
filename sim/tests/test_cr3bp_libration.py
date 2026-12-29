"""Ideal CR3BP equilibria and local stable/unstable directions.

The normalized point coordinates and scales are from both Data Output
examples in JPL's Three-Body Periodic Orbits API v1.0.
https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html
"""

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import (
    CR3BPSystem,
    cr3bp_l1_position_km,
    cr3bp_l1_state_km_s,
    propagate_cr3bp_reference_stm,
)
from sim.dynamics.orbit.cr3bp_research import cr3bp_jacobi_constant, cr3bp_libration_points


@pytest.mark.parametrize(
    "system,x1,x2,x3,xt",
    [
        (
            CR3BPSystem("Earth-Moon", 389703.2648292776, 1.215058560962404e-02, 1 / 382981.2891290545),
            0.8369151257723572,
            1.155682165444884,
            -1.005062645810278,
            0.4878494143903759,
        ),
        (
            CR3BPSystem("Saturn-Titan", 1195677.151917583, 2.366393158331484e-04, 1 / 212238.2726842311),
            0.9574961733241143,
            1.043256421347392,
            -1.00009859971421,
            0.4997633606841668,
        ),
    ],
    ids=["earth_moon", "saturn_titan"],
)
def test_jpl_libration_coordinates_and_native_linear_modes(system, x1, x2, x3, xt):
    yt = 0.8660254037844386
    expected = [[x1, 0, 0], [x2, 0, 0], [x3, 0, 0], [xt, yt, 0], [xt, -yt, 0]]
    points = cr3bp_libration_points(system=system)
    length, n, mu = system.distance_km, system.mean_motion_rad_s, system.mu
    np.testing.assert_allclose(cr3bp_l1_position_km(system) / length, x1, atol=1e-14, rtol=0)
    scale = np.array([length] * 3 + [length * n] * 3)
    for i, xyz in enumerate(expected, start=1):
        point = points[f"L{i}"]
        np.testing.assert_allclose(point / length, xyz, atol=1e-14, rtol=0)
        state = np.r_[point, np.zeros(3)]
        if i > 3:
            # Both distances are unity at the triangular points.
            c = cr3bp_jacobi_constant(state, system=system)
            assert c == pytest.approx(3 - mu * (1 - mu), abs=2e-15, rel=0)
            continue

        # Fitzpatrick, Celestial Mechanics, Eqs. 9.84–9.85, planar modes.
        # https://farside.ph.utexas.edu/teaching/celestial/Celestial/node86.html
        # Use the published coordinates, independent of OEL's Hessian.
        x = xyz[0]
        a = (1 - mu) / abs(x + mu) ** 3 + mu / abs(x - (1 - mu)) ** 3
        rate = np.sqrt((a - 2 + np.sqrt(a * (9 * a - 8))) / 2)
        duration_nd = 0.5
        final, phi = propagate_cr3bp_reference_stm(
            state,
            np.eye(6),
            duration_nd / n,
            0.0,
            system=system,
            numeric_backend="rust",
            integrator="rkf78",
            adaptive_atol=1e-14,
            adaptive_rtol=1e-13,
        )
        np.testing.assert_allclose((final - state) / scale, 0, atol=1e-13)
        for gamma in (rate, -rate):
            # From the y equation, (gamma² + A - 1) dy = -2 gamma dx.
            dy = -2 * gamma / (gamma**2 + a - 1)
            mode = np.array([1, dy, 0, gamma, gamma * dy, 0])
            mapped = (phi @ (scale * mode)) / scale
            np.testing.assert_allclose(mapped, np.exp(gamma * duration_nd) * mode, rtol=1e-10, atol=1e-12)


def test_l1_stays_between_primaries_when_the_more_massive_body_is_second():
    # Newton iteration could jump across P1 and converge to L3. Both
    # equilibria have zero acceleration, so residual checks alone miss this.
    system = CR3BPSystem(mu=1 - 1e-15, distance_km=1.0, mean_motion_rad_s=1.0)
    x = cr3bp_l1_state_km_s(system)[0]
    assert -system.mu < x < 1 - system.mu
    reflected = CR3BPSystem(mu=1 - system.mu, distance_km=1.0, mean_motion_rad_s=1.0)
    assert x == pytest.approx(-cr3bp_l1_position_km(reflected), abs=1e-14, rel=0)


@pytest.mark.parametrize("mu", [1e-36, 1e-47, 1e-49])
def test_inner_equilibrium_inside_propagator_distance_floor_is_unresolved(mu):
    # At 1e-47 the nearest L1 coordinate is one float below P2. At
    # 1e-49 it rounds onto P2. Both are inside the force model's clamp.
    system = CR3BPSystem(mu=mu, distance_km=1.0, mean_motion_rad_s=1.0)
    for solve in (cr3bp_l1_position_km, cr3bp_libration_points):
        with pytest.raises(ValueError, match="L1.*primary distance floor"):
            solve(system=system)


def test_inner_equilibrium_just_outside_primary_distance_floor():
    system = CR3BPSystem(mu=1e-35, distance_km=1.0, mean_motion_rad_s=1.0)
    # 80-digit bisection of 1-mu-r-(1-mu)/(1-r)^2+mu/r^2=0, r=P2-L1.
    expected = 1.4938015821849778e-12
    assert 1 - cr3bp_l1_position_km(system) == pytest.approx(expected, abs=1e-15, rel=0)
