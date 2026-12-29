"""Independent geometric and NAIF checks of orbital phase conventions."""

import numpy as np
import pytest

from sim.core.models import StateTruth
from sim.dynamics.orbit.elements import coe_to_rv_eci, coes_target_state_at_current_true_anomaly, rv_to_coe_eci
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.mission.modules import OrbitalElementsStationKeepMissionStrategy


@pytest.mark.parametrize("inc, node", [(0, 10), (45, 0), (180, 10)])
def test_on_target_circular_stationkeeping_is_independent_of_periapsis(inc, node):
    # A quarter turn from +X, with the velocity along -X in each plane.
    radius = 7000.0
    truth = StateTruth(
        position_eci_km=radius * np.array([0.0, np.cos(np.radians(inc)), np.sin(np.radians(inc))]),
        velocity_eci_km_s=np.array([-np.sqrt(EARTH_MU_KM3_S2 / radius), 0.0, 0.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.zeros(3),
        mass_kg=250.0,
        t_s=0.0,
    )
    for argp in (60, 120):
        target = dict(a_km=radius, e=0, inc_deg=inc, raan_deg=node, argp_deg=argp, ta_deg=25)
        out = OrbitalElementsStationKeepMissionStrategy(target_coes=target).update(truth=truth)
        np.testing.assert_allclose(out["desired_state_eci_6"][:3], truth.position_eci_km, atol=1e-9, rtol=0)
        np.testing.assert_allclose(out["desired_state_eci_6"][3:], truth.velocity_eci_km_s, atol=1e-12, rtol=0)
        np.testing.assert_allclose(out["fallback_thrust_eci_km_s2"], 0, atol=1e-15, rtol=0)


@pytest.mark.parametrize("ecc, inc, mean", [(0.2, 0, 303), (0.2, 180, 303), (0.4, 122, 303), (0.8, 63, 63)])
def test_elliptic_elements_and_circular_target_against_naif(ecc, inc, mean):
    spice = pytest.importorskip("spiceypy")
    mu = 4902.8
    rp = 2000.0
    # NAIF conics takes mean anomaly. Extended osculating elements supply
    # true anomaly, independent of OEL's Cartesian conversion in either direction.
    state = spice.conics([rp, ecc, *np.radians([inc, 10, 60, mean]), 0, mu], 0)
    nu = np.degrees(spice.oscltx(state, 0, mu)[8])
    coes = dict(a_km=rp / (1 - ecc), ecc=ecc, inc_deg=inc, raan_deg=10, argp_deg=60)
    r, v = coe_to_rv_eci(**coes, true_anomaly_deg=nu, mu_km3_s2=mu)
    np.testing.assert_allclose(r, state[:3], atol=1e-8, rtol=0)
    np.testing.assert_allclose(v, state[3:], atol=1e-12, rtol=0)
    recovered = rv_to_coe_eci(state[:3], state[3:], mu_km3_s2=mu)
    assert recovered.true_anomaly_deg == pytest.approx(nu, abs=1e-10)
    assert recovered.raan_deg == pytest.approx(0 if inc in (0, 180) else 10, abs=1e-10)
    assert recovered.argp_deg == pytest.approx({0: 70, 180: 50}.get(inc, 60), abs=1e-10)

    # On a circular target the new periapsis origin is arbitrary. A circular
    # orbit has equal mean and true anomaly, so NAIF can place it directly.
    target = dict(coes, a_km=rp, ecc=0, argp_deg=88)
    expected = spice.conics([rp, 0, *np.radians([inc, 10, 60, nu]), 0, mu], 0)
    desired = coes_target_state_at_current_true_anomaly(target, state, mu_km3_s2=mu)
    np.testing.assert_allclose(desired[:3], expected[:3], atol=1e-8, rtol=0)
    np.testing.assert_allclose(desired[3:], expected[3:], atol=1e-12, rtol=0)

    # A circular current orbit has no periapsis either. Stationkeeping can
    # select the point in that direction on the original eccentric orbit.
    reverse = coes_target_state_at_current_true_anomaly(coes, expected, mu_km3_s2=mu)
    np.testing.assert_allclose(reverse[:3], state[:3], atol=1e-8, rtol=0)
    np.testing.assert_allclose(reverse[3:], state[3:], atol=1e-12, rtol=0)
