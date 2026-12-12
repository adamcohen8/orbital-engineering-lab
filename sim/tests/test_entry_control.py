from __future__ import annotations

import math

import numpy as np
import pytest

from sim.core.models import StateTruth
from sim.flight_software.entry_control import AeroLoads, EntryControl, EntryControlConfig
from sim.utils.quaternion import dcm_to_quaternion_bn


def _state(*, q=None, omega=None, mass=211.0):
    return StateTruth(
        position_eci_km=np.array([6878.0, 0.0, 0.0]),
        velocity_eci_km_s=np.array([0.0, 7.6, 0.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]) if q is None else np.asarray(q),
        angular_rate_body_rad_s=np.zeros(3) if omega is None else np.asarray(omega),
        mass_kg=mass,
        t_s=0.0,
    )


def _z_rotation(angle):
    # DCM body-from-navigation, matching quaternion_to_dcm_bn.
    return np.array([[math.cos(angle), math.sin(angle), 0.0],
                     [-math.sin(angle), math.cos(angle), 0.0],
                     [0.0, 0.0, 1.0]])


def test_zero_error_returns_zero_control_and_preserves_zero_gimbal():
    control = EntryControl()
    command, telemetry = control.step(
        _state(), np.eye(3), np.zeros(3), AeroLoads(), np.zeros(3), 0.5, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    np.testing.assert_allclose(command.torque_body_nm, np.zeros(3))
    np.testing.assert_allclose(command.mode_flags["physical_force_eci_n"], np.zeros(3))
    np.testing.assert_allclose(telemetry["orientation_error_body_rad"], np.zeros(3), atol=1e-12)
    assert telemetry["mass_flow_kg_s"] == 0.0


def test_attitude_error_has_short_arc_sign_and_is_torque_limited():
    q = dcm_to_quaternion_bn(_z_rotation(math.radians(10.0)))
    control = EntryControl(EntryControlConfig(max_control_torque_n_m=0.1))
    _, telemetry = control.step(
        _state(q=q), np.eye(3), np.zeros(3), AeroLoads(), np.zeros(3), 0.5, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert telemetry["orientation_error_body_rad"][2] < 0.0
    assert abs(telemetry["attitude_torque_n_m"][2]) <= 0.1 + 1e-12


def test_surface_allocator_obeys_rate_limit_and_allocates_before_rcs():
    cfg = EntryControlConfig(surface_rate_rad_s=0.2, surface_limit_rad=0.3, rcs_max_torque_n_m=0.2)
    control = EntryControl(cfg)
    loads = AeroLoads(torque_body_nm=np.array([0.0, 0.0, 0.0]), control_jacobian_nm=np.eye(3))
    _, first = control.step(
        _state(), _z_rotation(math.radians(20.0)), np.zeros(3), loads, np.zeros(3), 0.5, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert np.max(np.abs(first["surface_rad"])) <= 0.1 + 1e-12
    assert np.max(np.abs(first["rcs_torque_n_m"])) <= cfg.rcs_max_torque_n_m + 1e-12
    _, second = control.step(
        _state(), _z_rotation(math.radians(20.0)), np.zeros(3), loads, np.zeros(3), 0.5, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert np.max(np.abs(second["surface_rad"])) <= 0.2 + 1e-12


def test_gimbal_is_rate_and_angle_limited_and_delivered_force_is_realized():
    cfg = EntryControlConfig(gimbal_limit_rad=math.radians(5.0), gimbal_rate_rad_s=math.radians(5.0))
    control = EntryControl(cfg)
    requested = np.array([0.0, 800.0, 800.0])
    command, telemetry = control.step(
        _state(), np.eye(3), np.zeros(3), AeroLoads(), requested, 0.5, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert telemetry["gimbal_angle_rad"] <= cfg.gimbal_limit_rad + 1e-12
    assert telemetry["gimbal_angle_rad"] <= cfg.gimbal_rate_rad_s * 0.5 + 1e-12
    assert np.linalg.norm(command.mode_flags["physical_force_eci_n"]) <= cfg.main_max_thrust_n + 1e-8
    assert telemetry["main_mass_flow_kg_s"] >= 0.0


def test_rcs_consumes_mass_and_dry_mass_stops_thrust():
    cfg = EntryControlConfig(rcs_max_torque_n_m=0.01)
    control = EntryControl(cfg)
    loads = AeroLoads(torque_body_nm=np.array([0.0, 0.0, 0.0]), control_jacobian_nm=np.zeros((3, 3)))
    _, telem = control.step(
        _state(omega=np.array([0.5, 0.0, 0.0])), np.eye(3), np.zeros(3), loads, np.zeros(3), 1.0, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert telem["rcs_mass_flow_kg_s"] > 0.0
    assert telem["rcs_propellant_kg"] > 0.0
    command, dry = control.step(
        _state(omega=np.array([0.5, 0.0, 0.0]), mass=187.0), np.eye(3), np.zeros(3), loads, np.array([800.0, 0.0, 0.0]), 1.0, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert dry["fuel_limited"]
    np.testing.assert_allclose(command.mode_flags["physical_force_eci_n"], np.zeros(3))


def test_engine_arm_torque_is_reported_and_removed_from_rcs_request():
    cfg = EntryControlConfig(
        main_engine_position_body_m=(-1.0, 0.0, 0.0),
        rcs_max_torque_n_m=100.0,
        max_control_torque_n_m=0.0,
    )
    control = EntryControl(cfg)
    loads = AeroLoads(control_jacobian_nm=np.zeros((3, 3)))
    _, telemetry = control.step(
        _state(), np.eye(3), np.zeros(3), loads, np.array([800.0, 0.0, 40.0]), 2.0, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    expected = np.cross(np.array(cfg.main_engine_position_body_m), telemetry["delivered_thrust_eci_n"])
    np.testing.assert_allclose(telemetry["engine_torque_body_n_m"], expected, atol=1e-10)
    np.testing.assert_allclose(telemetry["rcs_torque_n_m"], -expected, atol=1e-8)


def test_pointing_gate_inhibits_large_error_and_exposes_flag():
    control = EntryControl()
    command, telemetry = control.step(
        _state(), np.eye(3), np.zeros(3), AeroLoads(), np.array([0.0, 800.0, 0.0]), 0.5, 187.0, np.diag([12.0, 10.0, 8.0]),
    )
    assert not telemetry["pointing_gate_ok"]
    assert telemetry["burn_inhibited_pointing"]
    np.testing.assert_allclose(command.mode_flags["physical_force_eci_n"], np.zeros(3))


def test_bad_rotation_and_negative_time_are_rejected():
    with pytest.raises(ValueError, match="proper orthonormal"):
        EntryControl().step(_state(), np.ones((3, 3)), np.zeros(3), AeroLoads(), np.zeros(3), 1.0, 187.0, np.diag([12.0, 10.0, 8.0]))
    with pytest.raises(ValueError, match="positive"):
        EntryControl().step(_state(), np.eye(3), np.zeros(3), AeroLoads(), np.zeros(3), 0.0, 187.0, np.diag([12.0, 10.0, 8.0]))
