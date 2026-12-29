"""Analytical propulsion checks for synthetic stages, independent of engine telemetry formulas.

NASA Glenn Research Center, Specific Impulse and Ideal Rocket Equation
https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/specific-impulse/
https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/ideal-rocket-equation/
"""

from math import cos, log, radians, sin

import numpy as np
import pytest

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.presets.rockets import RocketStackPreset, RocketStagePreset
from sim.rocket import (
    GuidanceCommand,
    HoldAttitudeGuidance,
    RocketAeroConfig,
    RocketAscentSimulator,
    RocketSimConfig,
    RocketVehicleConfig,
)

_G0 = 9.80665
_STACK = RocketStackPreset(
    name="fixed exhaust velocities",
    stages=(
        RocketStagePreset(
            name="lower", dry_mass_kg=2.0, propellant_mass_kg=8.0, isp_s=250.0,
            max_thrust_n=4.0 * 250.0 * _G0, burn_time_s=2.0, diameter_m=1.0, length_m=3.0,
        ),
        RocketStagePreset(
            name="upper", dry_mass_kg=1.0, propellant_mass_kg=2.0, isp_s=310.0,
            max_thrust_n=310.0 * _G0, burn_time_s=2.0, diameter_m=0.5, length_m=1.0,
        ),
    ),
)


def _simulator(backend, *, axis=(1.0, 0.0, 0.0), **settings):
    return RocketAscentSimulator(
        RocketSimConfig(
            enable_drag=False, enable_j2=False, aero=RocketAeroConfig(enabled=False),
            numeric_backend=backend, **settings,
        ),
        RocketVehicleConfig(stack=_STACK, payload_mass_kg=5.0, thrust_axis_body=np.asarray(axis)),
        HoldAttitudeGuidance(throttle=1.0),
    )


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("rate_deg_s, expected_deg", [(30.0, 3.0), (90.0, 9.0), (180.0, 12.0)])
def test_rate_limited_thrust_and_pivot_moment(backend, rate_deg_s, expected_deg):
    sim = _simulator(
        backend, dt_s=0.1, tvc_max_gimbal_deg=12.0, tvc_rate_limit_deg_s=rate_deg_s,
        tvc_time_constant_s=0.001, tvc_pivot_offset_body_m=np.array([-2.0, 0.0, 0.0]),
    )
    state = sim.initial_state()
    state.attitude_quat_bn = np.array([1.0, 0.0, 0.0, 0.0])
    # After 100 time constants the lag is negligible. The 45 degree demand
    # hits the gimbal stop, then slews for 0.1 s along a circular arc.
    command = GuidanceCommand(throttle=0.5, thrust_vector_body_cmd=np.array([1.0, 1.0, 0.0]))
    end = sim.step(state, command)
    angle = radians(expected_deg)
    direction = np.array([cos(angle), sin(angle), 0.0])
    assert end._last_step_tvc_gimbal_deg == pytest.approx(expected_deg, abs=1e-11)
    np.testing.assert_allclose(end.thrust_vector_body, direction, rtol=0, atol=1e-14)
    np.testing.assert_allclose(end._last_step_thrust_axis_eci, direction, rtol=0, atol=1e-14)
    moment_z = -2.0 * (2.0 * 250.0 * _G0) * sin(angle)
    np.testing.assert_allclose(end._last_step_torque_body_nm, [0, 0, moment_z], rtol=1e-13, atol=1e-12)
    assert end.angular_rate_body_rad_s[2] == pytest.approx(moment_z * 0.1 / 2.0e4, rel=1e-12)


@pytest.mark.parametrize(
    "target, cone, rate, tau, expected_deg",
    [
        ((1.0, 1e-8, 0.0), 12.0, 1e-6, 0.001, 1e-7),
        ((1.0, 1e-13, 0.0), 12.0, 1e-11, 0.001, 1e-12),
        ((1.0, 1e-8, 0.0), 1e-7, 0.0, 0.001, 1e-7),
        ((-1.0, 0.0, 0.0), 180.0, 900.0, 0.001, 90.0),
        ((-1.0, 0.0, 0.0), 180.0, 1200.0, 0.001, 120.0),
        ((-1.0, 0.0, 0.0), 12.0, 0.0, 0.001, 12.0),
        ((-1.0, 0.0, 0.0), 180.0, 0.0, 0.1 / log(2.0), 90.0),
        ((-1.0, -1e-13, 0.0), 180.0, 900.0, 0.001, -90.0),
        ((-1.0, -1.5e-12, 0.0), 180.0, 450.0, 0.1 / log(2.0), -45.0),
    ],
)
def test_tvc_slew_preserves_unit_thrust_at_alignment_extremes(target, cone, rate, tau, expected_deg):
    sim = _simulator("rust", dt_s=0.1, tvc_max_gimbal_deg=cone, tvc_rate_limit_deg_s=rate, tvc_time_constant_s=tau)
    end = sim.step(sim.initial_state(), GuidanceCommand(throttle=1.0, thrust_vector_body_cmd=np.array(target)))
    # For antipodal vectors the first transverse body axis (+Y here)
    # resolves the otherwise ambiguous turn. A tiny -Y demand fixes its own arc.
    angle = radians(expected_deg)
    actual = end.thrust_vector_body
    assert np.linalg.norm(actual) == pytest.approx(1.0, abs=1e-14)
    assert actual[0] == pytest.approx(cos(angle), abs=1e-14)
    assert actual[1] == pytest.approx(sin(angle), rel=1e-13, abs=0.0)
    assert actual[2] == 0.0
    assert end._last_step_tvc_gimbal_deg == pytest.approx(abs(expected_deg), rel=1e-13, abs=0.0)


@pytest.mark.parametrize("axis", [[1.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
@pytest.mark.parametrize(
    "cone, rate, tau, azimuth",
    [
        (90.0, 200.0, 0.001, 180.0),
        (90.0000001, 0.0, 0.001, 90.0),
        (100.0, 200.0, 0.001, 180.0),
        (120.0, 200.0, 0.001, 180.0),
        (150.0, 200.0, 0.001, 180.0),
        (120.0, 0.0, 0.001, 90.0),
        (150.0, 0.0, 0.1 / log(2.0), 60.0),
        (135.0, 200.0, 0.001, 0.1),
        (179.9999999, 0.0, 0.001, 150.0),
    ],
)
def test_tvc_reversal_respects_cone_over_the_whole_slew(axis, cone, rate, tau, azimuth):
    sim = _simulator(
        "rust", axis=axis, dt_s=0.1, tvc_max_gimbal_deg=cone, tvc_rate_limit_deg_s=rate, tvc_time_constant_s=tau
    )
    state = sim.initial_state()
    nominal = axis / np.linalg.norm(axis)
    y = np.cross([0.0, 0.0, 1.0], nominal)
    y /= np.linalg.norm(y)
    z = np.cross(nominal, y)
    c, s = cos(radians(cone)), sin(radians(cone))
    bearing = radians(azimuth)
    first = c * nominal + s * y
    second = c * nominal + s * (cos(bearing) * y + sin(bearing) * z)
    for target in (first, second):
        cmd = GuidanceCommand(throttle=0.0, thrust_vector_body_cmd=target)
        for _ in range(64):
            start = state.thrust_vector_body
            state = sim.step(state, cmd)
            end = state.thrust_vector_body
            assert np.linalg.norm(end) == pytest.approx(1.0, abs=1e-14)
            # A chord bound measures slew without using the engine's angle helper.
            if rate > 0:
                assert np.linalg.norm(end - start) <= 2 * sin(radians(0.1 * rate) / 2) + 1e-14
            assert np.linalg.norm(end - start) <= np.linalg.norm(target - start) + 1e-14
            # Normalized points of the chord span the entire minor arc. Legal
            # endpoints alone can miss a forbidden excursion behind the cone.
            chord = np.linspace(start, end, 65)
            arc = chord / np.linalg.norm(chord, axis=1, keepdims=True)
            clearance = np.min(np.linalg.norm(arc + nominal, axis=1))
            assert clearance >= 2 * cos(radians(cone) / 2) - 1e-14
        np.testing.assert_allclose(state.thrust_vector_body, target, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "field, value",
    [
        ("active_stage_index", -1),
        ("active_stage_index", 0.5),
        ("stage_prop_remaining_kg", np.array([-1.0, 2.0])),
        ("stage_prop_remaining_kg", np.array([np.nan, 2.0])),
        ("stage_prop_remaining_kg", np.array([8.0])),
        ("mass_kg", 0.0),
        ("mass_kg", np.inf),
    ],
)
def test_invalid_propulsion_state_rejected_before_burn_or_staging(field, value):
    sim = _simulator("rust", dt_s=0.1, max_time_s=0.1)
    state = sim.initial_state()
    setattr(state, field, value)
    with pytest.raises(ValueError, match=field):
        sim.step(state, GuidanceCommand(throttle=1.0))
    with pytest.raises(ValueError, match=field):
        sim.run(state)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("mass_kg, dt_s", [(0.3, 0.1), (9.0, 0.1), (10.0, 2.0), (12.0, 2.0)])
def test_burn_and_separation_require_mass_for_the_active_stage(backend, mass_kg, dt_s):
    sim = _simulator(backend, dt_s=dt_s, max_time_s=dt_s)
    state = sim.initial_state()
    # The lower stage alone weighs 10 kg. Its separation must leave at
    # least 3 kg to carry the upper stage, even without a payload.
    state.mass_kg = mass_kg
    with pytest.raises(ValueError, match="mass_kg"):
        sim.step(state, GuidanceCommand(throttle=1.0))
    with pytest.raises(ValueError, match="mass_kg"):
        sim.run(state)
    assert state.mass_kg == mass_kg
    np.testing.assert_array_equal(state.stage_prop_remaining_kg, [8, 2])


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_partial_upper_stage_and_spent_stack_mass(backend):
    sim = _simulator(backend, dt_s=0.1, max_time_s=0.1)
    state = sim.initial_state()
    state.active_stage_index = 1
    state.payload_attached = False
    state.stage_prop_remaining_kg[:] = [0.0, 0.1]
    state.mass_kg = 1.1  # Upper dry mass plus the last tenth of a kilogram.
    end = sim.step(state, GuidanceCommand(throttle=1.0))
    assert end.active_stage_index == 2
    assert end.mass_kg == pytest.approx(0.0, abs=1e-14)
    assert sim.run(state).mass_kg[-1] == end.mass_kg

    # All indices at or above the stage count represent a spent stack.
    end.active_stage_index = 3
    assert sim.step(end, GuidanceCommand(throttle=1.0))._last_step_thrust_n == 0.0
    assert sim.run(end).mass_kg[-1] == end.mass_kg


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("propellant", [0.1, 0.3, 0.6])
def test_float32_tank_excess_must_round_trip_to_the_available_mass(backend, propellant):
    sim = _simulator(backend, dt_s=0.1, max_time_s=propellant)
    state = sim.initial_state()
    state.active_stage_index = 1
    state.payload_attached = False
    state.mass_kg = 1.0 + propellant
    original = np.array([0.0, propellant], dtype=np.float32)
    original.flags.writeable = False
    state.stage_prop_remaining_kg = original
    cmd = GuidanceCommand(throttle=1.0)
    end = state
    for _ in range(round(propellant / 0.1)):
        end = sim.step(end, cmd)
    assert end.active_stage_index == 2
    assert end.mass_kg == pytest.approx(0.0, abs=1e-14)
    result = sim.run(state)
    assert result.active_stage_index[-1] == 2
    assert result.mass_kg[-1] == pytest.approx(0.0, abs=1e-14)
    assert state.stage_prop_remaining_kg is original

    state.stage_prop_remaining_kg = original.copy()
    state.stage_prop_remaining_kg[1] = np.nextafter(original[1], np.float32(np.inf))
    with pytest.raises(ValueError, match="mass_kg"):
        sim.step(state, cmd)
    with pytest.raises(ValueError, match="mass_kg"):
        sim.run(state)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_float32_upper_tank_budget_survives_lower_stage_burn(backend):
    sim = _simulator(backend, dt_s=1.0)
    state = sim.initial_state()
    state.payload_attached = False
    state.mass_kg = 11.3
    state.stage_prop_remaining_kg = np.array([8.0, 0.3], dtype=np.float32)
    cmd = GuidanceCommand(throttle=1.0)
    upper = sim.step(sim.step(state, cmd), cmd)
    assert upper.active_stage_index == 1
    assert upper.stage_prop_remaining_kg[1] == pytest.approx(0.3, abs=1e-14)
    assert sim.step(upper, cmd).mass_kg == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_rounding_across_two_float32_tanks_preserves_the_supplied_balances(backend):
    sim = _simulator(backend, dt_s=1.0, max_time_s=2.0)
    state = sim.initial_state()
    state.payload_attached = False
    state.mass_kg = 3.6
    state.stage_prop_remaining_kg = np.array([0.3, 0.3], dtype=np.float32)
    coast = sim.step(state, GuidanceCommand(throttle=0.0))
    np.testing.assert_array_equal(coast.stage_prop_remaining_kg.astype(np.float32), state.stage_prop_remaining_kg)
    np.testing.assert_allclose(coast.stage_prop_remaining_kg, [0.3, 0.3], atol=1e-14, rtol=0)
    result = sim.run(state)
    np.testing.assert_allclose(result.mass_kg, [3.6, 1.3, 0.0], atol=1e-14, rtol=0)

    state.mass_kg -= 1e-7
    with pytest.raises(ValueError, match="mass_kg"):
        sim.run(state)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_fractional_burn_keeps_tanks_and_vehicle_mass_consistent(backend, dtype):
    sim = _simulator(backend, dt_s=0.1)
    start = sim.initial_state()
    start.stage_prop_remaining_kg = np.array([8, 2], dtype=dtype)
    start.stage_prop_remaining_kg.flags.writeable = False
    state = start
    # The lower stage burns 4 kg/s for two seconds, then drops 2 kg dry.
    for step in range(1, 21):
        state = sim.step(state, GuidanceCommand(throttle=1.0))
        remaining = 8.0 - step * 0.4
        np.testing.assert_allclose(state.stage_prop_remaining_kg, [remaining, 2.0], rtol=0, atol=1e-13)
        assert state.active_stage_index == (0 if step < 20 else 1)
        expected_mass = 8.0 + remaining + (2.0 if step < 20 else 0.0)
        assert state.mass_kg == pytest.approx(expected_mass, abs=1e-13)
    np.testing.assert_array_equal(start.stage_prop_remaining_kg, [8, 2])
    assert start.mass_kg == 18.0


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_two_stage_radial_burn_converges_to_ideal_delta_v(backend):
    # Each mass ratio ends just before the dry stage falls away.
    ideal_m_s = _G0 * (250.0 * log(18.0 / 10.0) + 310.0 * log(8.0 / 6.0))
    errors = []
    for steps_per_stage in (16, 32):
        dt = 2.0 / steps_per_stage
        sim = _simulator(backend, dt_s=dt)
        state = sim.initial_state()
        state.position_eci_km = np.array([7000.0, 0.0, 0.0])
        state.velocity_eci_km_s = np.zeros(3)
        state.attitude_quat_bn = np.array([1.0, 0.0, 0.0, 0.0])
        thrust_dv_m_s = 0.0
        for stage, (mass_kg, impulse_ns) in enumerate(((8.0, 8.0 * 250 * _G0), (5.0, 2.0 * 310 * _G0))):
            impulse = 0.0
            for _ in range(steps_per_stage):
                state = sim.step(state, GuidanceCommand(throttle=1.0))
                impulse += state._last_step_thrust_n * dt
                thrust_dv_m_s += state._last_step_thrust_accel_eci_km_s2[0] * dt * 1000.0
            assert impulse == pytest.approx(impulse_ns, rel=1e-13)
            assert state.mass_kg == pytest.approx(mass_kg, abs=1e-12)
            assert state.active_stage_index == stage + 1

        # Point-mass gravity opposes the radial thrust and decreases monotonically.
        gravity_loss = thrust_dv_m_s - state.velocity_eci_km_s[0] * 1000.0
        mu_dt = EARTH_MU_KM3_S2 * 4.0 * 1000.0
        assert mu_dt / state.position_eci_km[0] ** 2 < gravity_loss < mu_dt / 7000.0**2
        error = ideal_m_s - thrust_dv_m_s
        # Midpoint integration of v_e / m underestimates the integral.
        # Bound each error by interval length * step^2 * max(f'') / 24.
        bound = sum(
            _G0 * isp * (prop / dry_stack) ** 3 / (12 * steps_per_stage**2)
            for isp, prop, dry_stack in ((250, 8, 10), (310, 2, 6))
        )
        assert 0 < error < bound
        errors.append(error)
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.01)


def test_tvc_uses_body_frame_at_thrust_application():
    from sim.rocket import TVCSteeringGuidance

    class Steering:
        def command(self, state, sim_cfg, vehicle_cfg):
            half_angle = radians(2.0)
            return GuidanceCommand(
                throttle=0.5, attitude_quat_bn_cmd=np.array([cos(half_angle), 0, 0, sin(half_angle)]),
            )

    for mode, forward in (("cheater", True), ("cheater", False), ("dynamic", True)):
        sim = _simulator(
            "python", dt_s=0.1, attitude_mode=mode, tvc_time_constant_s=0.001,
            tvc_max_gimbal_deg=12.0, tvc_rate_limit_deg_s=180.0,
        )
        state = sim.initial_state()
        state.attitude_quat_bn = np.array([1.0, 0.0, 0.0, 0.0])
        guidance = TVCSteeringGuidance(Steering(), pass_through_attitude=forward)
        step = sim.step(state, guidance.command(state, sim.sim_cfg, sim.vehicle_cfg))
        expected = [cos(radians(4.0)), sin(radians(4.0)), 0.0]
        np.testing.assert_allclose(step._last_step_thrust_axis_eci, expected, atol=1e-12)
        gimbal = 0.0 if mode == "cheater" and forward else 4.0
        assert step._last_step_tvc_gimbal_deg == pytest.approx(gimbal)
