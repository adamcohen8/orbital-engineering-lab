"""Hand calculations using Basilisk 2.6.0 torque2Dipole and mtbFeedforward conventions."""

from __future__ import annotations

import numpy as np
import pytest

from sim.actuators.attitude import AttitudeActuator, MagnetorquerLimits
from sim.actuators.command_bus import ActuatorDemand, DemandMode
from sim.actuators.physical import MagnetorquerHardware
from sim.actuators.rust_physical import enable_hardware
from sim.core.models import Command
from sim.flight_software.contracts import MagnetorquerDipoleCommand


@pytest.mark.parametrize("q", [None, [0.0] * 4, [np.nan, 0, 0, 0], [1, 0, np.inf, 0], [1e200, 0, 0, 1e200]])
def test_eci_field_without_usable_attitude_cannot_deliver_torque(q):
    actuator = AttitudeActuator(magnetorquers=MagnetorquerLimits(np.ones(3)))
    result = actuator.apply(
        Command(
            torque_body_nm=np.array([1e-5, 0, 0]),
            mode_flags={"magnetic_field_eci_t": [0, 0, 3e-5], "current_attitude_quat_bn": q},
        ),
        {},
        1.0,
    )
    np.testing.assert_array_equal(result.torque_body_nm, np.zeros(3))
    np.testing.assert_array_equal(result.mode_flags["magnetorquer_dipole_cmd_a_m2"], np.zeros(3))
    assert result.mode_flags["magnetorquer_mode"] == "no_b_field_zero_torque"


@pytest.mark.parametrize("body_field", [False, True])
@pytest.mark.parametrize(
    "limits, dipole, torque_micro_nm",
    [([1, 1, 1], [0, 0.4, 0.2], [10, 4, -8]), ([1, 0.1, 0.15], [0, 0.1, 0.15], [3.5, 3, -2])],
)
def test_oblique_field_projection_and_per_rod_saturation(body_field, limits, dipole, torque_micro_nm):
    # A quarter-turn about Z takes (10,20,20) µT in ECI to (20,-10,20) µT in body.
    # Of the requested (14,2,-4) µN m, (4,-2,4) is parallel to B, hence unreachable.
    # The minimum dipole (0,.4,.2) is perpendicular to B before clipping.
    flags = (
        {"magnetic_field_body_t": [20e-6, -10e-6, 20e-6], "current_attitude_quat_bn": [0] * 4}
        if body_field
        else {"magnetic_field_eci_t": [10e-6, 20e-6, 20e-6], "current_attitude_quat_bn": [1, 0, 0, 1]}
    )
    actuator = AttitudeActuator(magnetorquers=MagnetorquerLimits(np.array(limits)))
    result = actuator.apply(Command(torque_body_nm=np.array([14e-6, 2e-6, -4e-6]), mode_flags=flags), {}, 1.0)
    np.testing.assert_allclose(result.mode_flags["magnetorquer_dipole_cmd_a_m2"], dipole, rtol=0, atol=3e-16)
    np.testing.assert_allclose(result.torque_body_nm, 1e-6 * np.array(torque_micro_nm), rtol=0, atol=1e-20)


@pytest.mark.parametrize("native", [False, True])
def test_commanded_dipole_hardware_reports_requested_and_realized_torque(native):
    device = MagnetorquerHardware("rods", max_dipole_a_m2=(1, 0.1, 0.15), magnetic_field_body_t=(20e-6, -10e-6, 20e-6))
    if native:
        pytest.importorskip("oel_rust_orbit")
        enable_hardware(device)
    demand = ActuatorDemand("rods", DemandMode.COMMANDED, None, MagnetorquerDipoleCommand((0, 0.4, 0.2)))
    result = device.advance(demand, start_time_ns=0, end_time_ns=1_000_000_000)
    assert result.saturated
    np.testing.assert_allclose(result.requested_torque_n_m, [10e-6, 4e-6, -8e-6], rtol=0, atol=3e-21)
    np.testing.assert_allclose(result.realized_torque_n_m, [3.5e-6, 3e-6, -2e-6], rtol=0, atol=3e-21)
    if native:
        assert hasattr(device, "_native_interval_context")
