"""Analytical spacecraft burn and coast checks for the two command conventions."""

from math import log
from unittest.mock import patch

import numpy as np
import pytest

from sim.actuators.attitude import AttitudeActuator, ReactionWheelLimits
from sim.actuators.combined import CombinedActuator
from sim.actuators.command_bus import ActuatorDemand, DemandMode
from sim.actuators.faults import ActuatorFaultConfig, FaultedActuator, apply_actuator_faults
from sim.actuators.orbital import OrbitalActuator, OrbitalActuatorLimits, RcsClusterLimits, RcsThruster
from sim.actuators.physical import IdealWrenchHardware
from sim.actuators.rust_physical import enable_hardware
from sim.core.models import Command, StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.flight_software import IdealWrenchCommand


def _case(backend, coupled):
    if backend == "rust":
        pytest.importorskip("oel_rust_orbit")
    # Keep the native two-body kernels active. With mu=1 and r=1e9 km
    # gravity contributes less than 7e-14 m/s over even the longest test.
    dynamics = OrbitalAttitudeDynamics(
        1.0,
        np.eye(3),
        propagate_attitude=coupled,
        orbit_substep_s=0.25,
        attitude_substep_s=0.25,
        orbit_propagator=OrbitPropagator(numeric_backend=backend),
        attitude_numeric_backend=backend,
    )
    initial = StateTruth(
        np.array([1e9, 0.0, 0.0]),
        np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        100.0,
        12.0,
    )
    return dynamics, initial


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("dry_mass, burn_s", [(100.0, 0.0), (99.75, 2.0), (99.5, 4.0), (98.0, 4.0)])
def test_actuator_interval_mass_stops_prescribed_acceleration_at_dry_mass(backend, coupled, dry_mass, burn_s):
    dynamics, initial = _case(backend, coupled)
    # For an acceleration command the actuator uses initial mass to budget
    # 245.16625 N / (200 s * g0) = 0.125 kg/s. Acceleration is held until cutoff.
    request = Command(
        np.array([0.0, 0.0024516625, 0.0]), mode_flags={"current_mass_kg": 100.0, "min_mass_kg": dry_mass}
    )
    limits = OrbitalActuatorLimits(max_accel_km_s2=1.0, max_throttle_rate_km_s2_s=1.0, isp_s=200.0)
    applied = OrbitalActuator().apply(request, {"orbital": limits}, 4.0)
    result = dynamics.step(initial, applied, {}, 4.0)

    assert "mass_flow_kg_s" not in applied.mode_flags
    assert applied.mode_flags["delta_mass_kg"] == pytest.approx(0.5, abs=1e-15)
    assert result.mass_kg == 100.0 - 0.125 * burn_s
    dv = 2.4516625 * burn_s
    assert result.velocity_eci_km_s[1] * 1000 == pytest.approx(dv, abs=1e-12)
    assert result.position_eci_km[1] * 1000 == pytest.approx(dv * (4.0 - 0.5 * burn_s), abs=1e-11)
    assert result.t_s == 16.0
    if backend == "rust" and coupled:
        assert dynamics.orbit_propagator.last_numeric_path == "rust_native_mechanical"


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("coupled", [False, True])
def test_realized_constant_force_and_coast_match_ideal_rocket_equation(backend, coupled):
    dynamics, initial = _case(backend, coupled)
    device = IdealWrenchHardware("main", max_force_n=245.16625, specific_impulse_s=200.0)
    if backend == "rust":
        enable_hardware(device)
    requested = IdealWrenchCommand((0.0, 300.0, 0.0), (0.0, 0.0, 0.0))
    demand = ActuatorDemand("main", DemandMode.COMMANDED, None, requested)
    actual = device.advance(demand, start_time_ns=0, end_time_ns=64_000_000_000)
    assert actual.saturated
    assert actual.mass_flow_kg_s == pytest.approx(0.125, abs=1e-15)
    command = Command(
        mode_flags={
            "physical_force_body_n": actual.realized_force_n,
            "mass_flow_kg_s": actual.mass_flow_kg_s,
            "min_mass_kg": 92.5,
        }
    )
    result = dynamics.step(initial, command, {}, 64.0)

    # NASA Glenn, Ideal Rocket Equation. Integrate v(t) over the 60 s burn
    # for displacement, then add four seconds at the terminal velocity.
    exhaust_speed = 200.0 * 9.80665
    dv = exhaust_speed * log(100.0 / 92.5)
    burn_distance = exhaust_speed * 60.0 - (92.5 / 0.125) * dv
    assert result.mass_kg == 92.5
    assert result.velocity_eci_km_s[1] * 1000 == pytest.approx(dv, abs=1e-10)
    assert result.position_eci_km[1] * 1000 == pytest.approx(burn_distance + 4.0 * dv, abs=1e-8)
    if backend == "rust" and coupled:
        assert dynamics.orbit_propagator.last_numeric_path == "rust_native_coupled_mechanical"


def _offset_thruster_request(initial, dry_mass, independent_nm):
    request = Command(
        np.array([0.0, 0.0024516625, 0.0]),
        np.array([0.0, 0.0, independent_nm]),
        {"current_mass_kg": 100.0, "current_attitude_quat_bn": initial.attitude_quat_bn, "min_mass_kg": dry_mass},
    )
    limits = OrbitalActuatorLimits(
        max_accel_km_s2=1.0,
        max_throttle_rate_km_s2_s=1.0,
        isp_s=200.0,
        thruster_position_body_m=np.array([0.001, 0.0, 0.0]),
        thruster_direction_body=np.array([0.0, -1.0, 0.0]),
    )
    return request, limits


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("dry_mass,burn_s", [(100.0, 0.0), (99.75, 2.0), (99.5, 4.0)])
@pytest.mark.parametrize("independent_nm,scale", [(0.0, 1.0), (0.02, 1.0), (0.02, 0.5), (0.02, 0.0)])
def test_offset_thruster_only_adds_torque_during_burn(backend, dry_mass, burn_s, independent_nm, scale):
    dynamics, initial = _case(backend, True)
    request, limits = _offset_thruster_request(initial, dry_mass, independent_nm)
    applied = OrbitalActuator().apply(request, {"orbital": limits}, 4.0)
    if scale != 1.0:
        applied = apply_actuator_faults(applied, ActuatorFaultConfig(stuck_off=scale == 0.0, torque_scale=scale))
    result = dynamics.step(initial, applied, {}, 4.0)

    # Izz = 1 kg m². Only the 1 mm mount moment ends with the burn.
    expected = scale * (4.0 * independent_nm + burn_s * 0.001 * 245.16625)
    assert result.angular_rate_body_rad_s[2] == pytest.approx(expected, abs=1e-12)
    assert applied.torque_body_nm[2] == pytest.approx(scale * (independent_nm + 0.24516625), abs=1e-15)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("dry_mass,burn_s", [(100.0, 0.0), (99.75, 2.0), (99.5, 4.0)])
@pytest.mark.parametrize("explicit_flow", [False, True])
def test_balanced_rcs_pair_stops_at_dry_mass_and_wheels_keep_turning(backend, dry_mass, burn_s, explicit_flow):
    dynamics, initial = _case(backend, True)
    # Equal and opposite jets provide a pure couple with no net acceleration.
    jets = tuple(
        RcsThruster(str(sign), np.array([sign * 0.001, 0.0, 0.0]), np.array([0.0, sign, 0.0]), 245.16625, isp_s=200.0)
        for sign in (-1, 1)
    )
    cluster = RcsClusterLimits(jets, allocation_mode="torque_only", pulse_quantum_s=1.0, numeric_backend=backend)
    limits = OrbitalActuatorLimits(max_accel_km_s2=1.0, rcs_cluster=cluster)
    wheels = ReactionWheelLimits(np.full(3, 0.02), np.ones(3), numeric_backend=backend)
    actuator = CombinedActuator(orbital=OrbitalActuator(), attitude=AttitudeActuator(reaction_wheels=wheels))
    request = Command(
        torque_body_nm=np.array([0.0, 0.0, 0.26516625]),
        mode_flags={"current_mass_kg": 100.0, "min_mass_kg": dry_mass},
    )
    applied = actuator.apply(request, {"orbital": limits}, 4.0)
    np.testing.assert_array_equal(applied.thrust_eci_km_s2, np.zeros(3))
    assert applied.mode_flags["delta_mass_kg"] == pytest.approx(0.5, abs=1e-14)
    if explicit_flow:
        applied.mode_flags["mass_flow_kg_s"] = 0.125
    result = dynamics.step(initial, applied, {}, 4.0)
    assert result.angular_rate_body_rad_s[2] == pytest.approx(0.02 * 4.0 + 0.24516625 * burn_s, abs=1e-12)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("physical", [False, True])
def test_stuck_off_fault_prevents_both_impulse_and_propellant_use(backend, physical):
    dynamics, initial = _case(backend, True)
    request = Command(
        np.array([0.0, 0.0024516625, 0.0]), mode_flags={"current_mass_kg": 100.0, "min_mass_kg": 95.0}
    )
    limits = OrbitalActuatorLimits(max_accel_km_s2=1.0, max_throttle_rate_km_s2_s=1.0, isp_s=200.0)
    nominal = OrbitalActuator().apply(request, {"orbital": limits}, 4.0)
    if physical:
        nominal.mode_flags.update(
            physical_force_body_n=(0.0, 145.16625, 0.0), physical_force_eci_n=(0.0, 100.0, 0.0), mass_flow_kg_s=0.125
        )
    applied = apply_actuator_faults(nominal, ActuatorFaultConfig(stuck_off=True))
    result = dynamics.step(initial, applied, {}, 4.0)
    assert result.velocity_eci_km_s[1] == 0.0
    assert result.mass_kg == initial.mass_kg
    assert applied.mode_flags["delta_mass_kg"] == 0.0
    assert nominal.mode_flags["delta_mass_kg"] == pytest.approx(0.5)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("coupled", [False, True])
def test_thrust_fault_scales_both_physical_force_frames(backend, coupled):
    dynamics, initial = _case(backend, coupled)
    nominal = Command(
        np.array([0.0, 0.0006, 0.0004]),
        mode_flags={
            "physical_force_body_n": np.array([0.0, 60.0, 0.0]),
            "physical_force_eci_n": (0.0, 0.0, 40.0),
        },
    )
    applied = apply_actuator_faults(nominal, ActuatorFaultConfig(thrust_scale=0.25))
    result = dynamics.step(initial, applied, {}, 4.0)

    # At identity attitude, 15 N and 10 N on 100 kg for four seconds.
    np.testing.assert_allclose(result.velocity_eci_km_s * 1000, [0.0, 0.6, 0.4], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(nominal.mode_flags["physical_force_body_n"], [0.0, 60.0, 0.0])
    assert nominal.mode_flags["physical_force_eci_n"] == (0.0, 0.0, 40.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("dry_mass,burn_s,explicit_flow", [(100., 0., True), (99.75, 2., True), (99.5, 4., False)])
def test_physical_thrust_bias_is_inertial_and_ends_at_cutoff(backend, coupled, dry_mass, burn_s, explicit_flow):
    from sim import rust_orbit_backend

    dynamics, initial = _case(backend, coupled)
    # Spin around the thrust axis. A body-fixed Z bias would rotate.
    initial.angular_rate_body_rad_s[1] = 0.5
    flags = {
        "physical_force_body_n": (0., 40., 0.),
        "physical_force_eci_n": (0., 20., 0.),
        "delta_mass_kg": 0.5,
        "min_mass_kg": dry_mass,
    }
    if explicit_flow:
        flags["mass_flow_kg_s"] = 0.125
    nominal = Command(np.array([0., 0.0006, 0.]), mode_flags=flags)
    applied = apply_actuator_faults(
        nominal, ActuatorFaultConfig(thrust_scale=0.25, thrust_bias_eci_km_s2=np.array([0., 0., 0.0001]))
    )
    with patch.object(rust_orbit_backend, "rk4_coupled_callback", wraps=rust_orbit_backend.rk4_coupled_callback) as rk4:
        result = dynamics.step(initial, applied, {}, 4.0)
        if backend == "rust" and coupled and burn_s:
            assert rk4.called

    # The scaled 15 N force follows the rocket equation. The additive
    # 0.1 m/s² remains independent of mass throughout the burn.
    assert result.mass_kg == dry_mass
    dv_y = 15.0 / 0.125 * log(100.0 / dry_mass)
    np.testing.assert_allclose(result.velocity_eci_km_s * 1000, [0., dv_y, 0.1 * burn_s], rtol=0, atol=1e-12)
    assert result.position_eci_km[2] * 1000 == pytest.approx(0.1 * burn_s * (4.0 - 0.5 * burn_s), abs=1e-12)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("coupled", [False, True])
def test_nested_physical_faults_preserve_zero_force_precedence_and_stuck_off(backend, coupled):
    dynamics, initial = _case(backend, coupled)
    nominal = Command(np.array([0., 0.01, 0.]), mode_flags={"physical_force_body_n": (0., 0., 0.)})
    first = apply_actuator_faults(nominal, ActuatorFaultConfig(thrust_bias_eci_km_s2=np.array([0., 0., 0.0004])))
    outer = ActuatorFaultConfig(thrust_scale=0.5, thrust_bias_eci_km_s2=np.array([0., 0., -0.0001]))
    second = apply_actuator_faults(first, outer)
    result = dynamics.step(initial, second, {}, 4.0)
    np.testing.assert_allclose(result.velocity_eci_km_s * 1000, [0., 0., 0.4], rtol=0, atol=1e-12)
    if backend == "rust" and coupled:
        assert dynamics.orbit_propagator.last_numeric_path == "rust_native_mechanical"

    off = apply_actuator_faults(second, ActuatorFaultConfig(stuck_off=True))
    assert dynamics.step(initial, off, {}, 4.0).velocity_eci_km_s[2] == 0.0
    wrapped_off = apply_actuator_faults(off, outer)
    assert dynamics.step(initial, wrapped_off, {}, 4.0).velocity_eci_km_s[2] == 0.0
    assert dynamics.step(initial, first, {}, 4.0).velocity_eci_km_s[2] == pytest.approx(0.0016)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_physical_bias_cutoff_uses_interval_mass_even_when_acceleration_field_cancels(backend):
    dynamics, initial = _case(backend, True)
    nominal = Command(
        np.array([0., 0., -0.0001]),
        mode_flags={"physical_force_eci_n": (0., 0., 0.), "delta_mass_kg": 0.5, "min_mass_kg": 99.75},
    )
    applied = apply_actuator_faults(nominal, ActuatorFaultConfig(thrust_bias_eci_km_s2=np.array([0., 0., 0.0001])))
    np.testing.assert_array_equal(applied.thrust_eci_km_s2, np.zeros(3))
    result = dynamics.step(initial, applied, {}, 4.0)
    assert result.mass_kg == 99.75
    assert result.velocity_eci_km_s[2] * 1000 == pytest.approx(0.2, abs=1e-12)


def test_cancelled_physical_bias_keeps_native_force_dispatch():
    dynamics, initial = _case("rust", True)
    nominal = Command(mode_flags={"physical_force_eci_n": (0., 25., 0.)})
    bias = np.array([0., 0., 0.0001])
    first = apply_actuator_faults(nominal, ActuatorFaultConfig(thrust_bias_eci_km_s2=bias))
    second = apply_actuator_faults(first, ActuatorFaultConfig(thrust_bias_eci_km_s2=-bias))
    assert "actuator_fault_thrust_bias_eci_km_s2" not in second.mode_flags
    result = dynamics.step(initial, second, {}, 4.0)
    np.testing.assert_allclose(result.velocity_eci_km_s * 1000, [0., 1., 0.], rtol=0, atol=1e-12)
    assert dynamics.orbit_propagator.last_numeric_path == "rust_native_coupled_mechanical"


def test_physical_thrust_bias_rejects_nonfinite_input():
    nominal = Command(mode_flags={"physical_force_eci_n": (0., 25., 0.)})
    with pytest.raises(ValueError, match="thrust_bias_eci_km_s2"):
        apply_actuator_faults(nominal, ActuatorFaultConfig(thrust_bias_eci_km_s2=np.array([0., 0., np.nan])))


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("dry_mass,burn_s", [(100.0, 0.0), (99.75, 2.0), (99.5, 4.0)])
@pytest.mark.parametrize("outer_scale,inner_bias,outer_bias", [(1.0, 0.0, 0.0), (0.25, 0.004, -0.003)])
def test_nested_faults_remove_only_the_scaled_jet_moment_at_cutoff(
    backend, dry_mass, burn_s, outer_scale, inner_bias, outer_bias
):
    dynamics, initial = _case(backend, True)
    request, limits = _offset_thruster_request(initial, dry_mass, 0.02)
    inner = ActuatorFaultConfig(torque_scale=0.5, torque_bias_body_nm=np.array([0.0, 0.0, inner_bias]))
    outer = ActuatorFaultConfig(
        torque_scale=outer_scale,
        torque_bias_body_nm=np.array([0.0, 0.0, outer_bias]),
        thrust_bias_eci_km_s2=np.array([0.0, 0.0, 0.0001]),
    )
    actuator = FaultedActuator(FaultedActuator(OrbitalActuator(), inner), outer)
    applied = actuator.apply(request, {"orbital": limits}, 4.0)
    result = dynamics.step(initial, applied, {}, 4.0)

    independent_nm = outer_scale * (0.5 * 0.02 + inner_bias) + outer_bias
    jet_nm = outer_scale * 0.5 * 0.24516625
    assert result.angular_rate_body_rad_s[2] == pytest.approx(4.0 * independent_nm + burn_s * jet_nm, abs=1e-12)
    assert result.velocity_eci_km_s[2] * 1000 == pytest.approx(0.1 * burn_s, abs=1e-12)
    assert applied.mode_flags["actuator_fault_torque_scale"] == outer_scale * 0.5
