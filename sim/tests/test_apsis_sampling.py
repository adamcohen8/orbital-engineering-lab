"""Off-grid section times, native state synchronization and numerical limits."""
import math
from dataclasses import replace

import numpy as np
import pytest

from sim.analysis.apsis import sample_apsis
from sim.config.scenario_yaml import scenario_config_from_dict
from sim.core.models import StateTruth
from sim.dynamics.planetary.definitions import BODIES
from sim.dynamics.planetary.runtime import create_runtime
from sim.tests.test_planetary_attitude import rotating


@pytest.mark.parametrize("kind,body,e,offset", [
    ("periapse", "saturn", 0.1, 3.25),
    ("apoapse", "moon", 0.42, -7.125),
])
def test_native_sample_matches_kepler_and_free_rotation(kind, body, e, offset):
    # Independent Kepler reference via eccentric anomaly, starting before the apsis.
    mu = BODIES[body].mu_km3_s2
    a = 3 * BODIES[body].reference_radius_km
    n = math.sqrt(mu / a**3)
    target = 0.0 if kind == "periapse" else math.pi
    E = target - 0.3
    epoch = 37.375
    flight = (target - E + e * math.sin(E)) / n
    expected = epoch + flight
    omega = 0.6 * n
    raw = rotating(body, duration=4 * flight)
    raw["simulator"]["dt_s"] = flight
    raw["objects"]["probe"]["initial_state"] = {
        "position_inertial_km": [a * (math.cos(E) - e), a * math.sqrt(1-e**2) * math.sin(E), 0],
        "velocity_inertial_km_s": (a*n/(1-e*math.cos(E)) *
                                    np.array([-math.sin(E), math.sqrt(1-e**2)*math.cos(E), 0])).tolist(),
        "angular_rate_body_rad_s": [0, 0, omega],
    }
    raw["simulator"]["dynamics"]["orbit"]["integrator"] = "rk4"
    errors = []
    for divisions in (4, 8):
        dt = flight / divisions
        raw["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = dt
        raw["simulator"]["dynamics"]["attitude"]["attitude_substep_s"] = dt
        cfg = scenario_config_from_dict(raw)
        runtime = create_runtime("probe", cfg.objects["probe"], cfg)
        checkpoint = replace(runtime.truth, t_s=epoch)
        event = runtime.dynamics.sample_apsis(
            checkpoint, (expected - 0.1*flight, expected + 0.13*flight), kind=kind,
            nominal_time_s=expected-offset, time_tolerance_s=1e-8,
        )
        assert event is not None
        errors.append(abs(event.event_time_s - expected))
        assert event.timing_residual_s == event.event_time_s - event.nominal_time_s
        assert abs(event.timing_residual_s - offset) < 0.2
        lo, hi = event.root_bracket_s
        assert lo <= event.event_time_s <= hi and hi-lo <= 1e-8
        state = event.state
        np.testing.assert_allclose(state.position_eci_km / a, [math.cos(target)-e, 0, 0], atol=2e-5)
        angle = omega * (event.event_time_s - epoch)
        np.testing.assert_allclose(state.attitude_quat_bn, [math.cos(angle/2), 0, 0, math.sin(angle/2)], atol=2e-7)
        np.testing.assert_allclose(state.angular_rate_body_rad_s, [0, 0, omega])
        assert runtime.dynamics._step_start_s is None
        assert runtime.dynamics.orbit_propagator.last_adaptive_info is None
        assert checkpoint.t_s == epoch
    assert errors[1] < errors[0] / 5


def sampled(t, speed):
    return StateTruth(np.array([1., 0, 0]), np.array([speed, 2., 0]),
                      np.array([1., 0, 0, 0]), np.zeros(3), 20., t)


def test_direction_endpoint_ownership_and_absent_prediction():
    def evaluator(t):
        return sampled(t, t - 1)

    event = sample_apsis(evaluator, (0, 1), kind="periapse")
    assert event.event_time_s == 1 and event.root_bracket_s == (1, 1)
    assert event.nominal_time_s is event.timing_residual_s is None
    # A tiny incoming speed and an exact right-endpoint zero remain unresolved
    # at the configured noise floor.  This also covers a numerically circular
    # trajectory whose radial dot product rounds to zero at the endpoint.
    assert sample_apsis(
        lambda t: sampled(t, -1e-13 * (1.0 - t)),
        (0, 1),
        kind="periapse",
        radial_noise_floor_km_s=1e-12,
    ) is None
    assert sample_apsis(evaluator, (1, 2), kind="periapse") is None
    assert sample_apsis(evaluator, (0, 2), kind="apoapse") is None
    assert sample_apsis(lambda t: sampled(t, 0.), (0, 1), kind="periapse") is None
    assert sample_apsis(lambda t: sampled(t, (t-0.5)*1e-14), (0, 1), kind="periapse") is None
    with pytest.raises(ValueError, match="timestamp"):
        sample_apsis(lambda t: sampled(t+1, t-1), (0, 2), kind="periapse")
    with pytest.raises(ValueError, match="finite radial"):
        sample_apsis(lambda t: sampled(t, np.nan), (0, 2), kind="periapse")


def test_adjacent_clock_ticks_respect_open_left_endpoint():
    lo = 2.0**32
    hi = math.nextafter(lo, math.inf)
    # No representable midpoint. Rounding to nearest would choose lo.
    def evaluator(t):
        return sampled(t, (t - lo) - (hi - lo) / 2)

    event = sample_apsis(evaluator, (lo, hi), kind="periapse", nominal_time_s=hi)
    assert event.event_time_s == hi
    assert event.timing_residual_s == 0.0
    assert event.root_bracket_s == (lo, hi)
    with pytest.raises(ValueError, match="clock resolution"):
        sample_apsis(evaluator, (lo, hi), kind="periapse", time_tolerance_s=(hi - lo) / 2)


@pytest.mark.parametrize("checkpoint", [0.2, 0.3])
def test_apsis_bracket_uses_elapsed_step_timestamp(checkpoint):
    end = 0.9
    crossing = checkpoint + (end - checkpoint)
    assert crossing != end

    def evaluator(t):
        # Native stepping reconstructs the clock from the elapsed interval.
        actual = checkpoint + (t - checkpoint)
        return sampled(actual, crossing - actual)

    if crossing > end:
        with pytest.raises(ValueError, match="timestamp"):
            sample_apsis(evaluator, (checkpoint, end), kind="apoapse")
    else:
        event = sample_apsis(evaluator, (checkpoint, end), kind="apoapse")
        assert event.event_time_s == crossing
        assert event.root_bracket_s == (crossing, crossing)


def test_earth_onp_trajectory_uses_its_own_origin_and_clock():
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.dynamics.orbit.two_body import propagate_two_body_rk4

    radius, ecc = 8000.0, 0.12
    vp = math.sqrt(EARTH_MU_KM3_S2 * (1 + ecc) / radius)
    peri = np.array([radius, 0., 0., 0., vp, 0.])
    accel = np.zeros(3)
    # Manufacture a native checkpoint four seconds before the known perigee.
    before = propagate_two_body_rk4(peri, -4., EARTH_MU_KM3_S2, accel)
    checkpoint = replace(sampled(101., 0.), position_eci_km=before[:3], velocity_eci_km_s=before[3:])

    def state_at_time(t):
        x = propagate_two_body_rk4(before, t - checkpoint.t_s, EARTH_MU_KM3_S2, accel)
        return replace(checkpoint, position_eci_km=x[:3], velocity_eci_km_s=x[3:], t_s=t)

    event = sample_apsis(state_at_time, (102., 108.5), kind="periapse", nominal_time_s=106.)
    assert event.event_time_s == pytest.approx(105., abs=1e-6)
    assert event.timing_residual_s == pytest.approx(-1., abs=1e-6)
    np.testing.assert_allclose(event.state.position_eci_km, peri[:3], atol=1e-5)
