from __future__ import annotations

import numpy as np
import pytest

from sim.control.attitude.bdot_magnetorquer import MagnetorquerBdotController
from sim.control.attitude.cmg_steering import CMGSteeringController
from sim.control.attitude.wheel_desaturation import WheelDesaturationController
from sim.control.orbit.electric_propulsion import ElectricPropulsionController
from sim.control.orbit.gimbaled_thruster import GimbaledThrusterController
from sim.control.orbit.rcs_allocator import RCSAllocationAwareController
from sim.core.models import Command, StateBelief


class _ConstantController:
    def __init__(self, thrust=None, torque=None):
        self.thrust = np.zeros(3, dtype=float) if thrust is None else np.array(thrust, dtype=float)
        self.torque = np.zeros(3, dtype=float) if torque is None else np.array(torque, dtype=float)

    def act(self, belief, t_s, budget_ms):
        return Command(thrust_eci_km_s2=self.thrust.copy(), torque_body_nm=self.torque.copy(), mode_flags={"mode": "base"})


def _joint_belief(*, omega=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), extra=()) -> StateBelief:
    state = np.hstack(
        (
            np.array([7000.0, 0.0, 0.0], dtype=float),
            np.array([0.0, 7.5, 0.0], dtype=float),
            np.array(quat, dtype=float),
            np.array(omega, dtype=float),
            np.array(extra, dtype=float),
        )
    )
    return StateBelief(state=state, covariance=np.eye(state.size), last_update_t_s=0.0)


def test_magnetorquer_bdot_outputs_b_field_aware_torque() -> None:
    ctrl = MagnetorquerBdotController(magnetic_field_body_t=np.array([0.0, 0.0, 5.0e-5]), gain=1.0e5)

    cmd = ctrl.act(_joint_belief(omega=(0.01, 0.0, 0.02)), t_s=0.0, budget_ms=1.0)

    assert cmd.mode_flags["mode"] == "magnetorquer_bdot"
    assert "magnetic_field_body_t" in cmd.mode_flags
    assert abs(float(cmd.torque_body_nm[2])) < 1e-15
    assert np.linalg.norm(cmd.torque_body_nm) > 0.0


def test_magnetorquer_bdot_zero_torque_limit_is_fail_closed() -> None:
    ctrl = MagnetorquerBdotController(
        magnetic_field_body_t=np.array([0.0, 0.0, 3.0e-5]),
        gain=2.0e3,
        max_torque_nm=0.0,
    )

    cmd = ctrl.act(_joint_belief(omega=(0.1, 0.0, 0.0)), t_s=0.0, budget_ms=1.0)

    assert np.array_equal(cmd.torque_body_nm, np.zeros(3))


def test_wheel_desaturation_reads_extended_state_momentum() -> None:
    ctrl = WheelDesaturationController(momentum_state_slice=(13, 16), momentum_threshold_nms=0.1, max_unload_torque_nm=0.02)

    cmd = ctrl.act(_joint_belief(extra=(1.0, 0.0, 0.0)), t_s=0.0, budget_ms=1.0)

    assert cmd.mode_flags["wheel_desaturation_requested"] is True
    assert np.allclose(cmd.torque_body_nm, np.array([-0.02, 0.0, 0.0]))


def test_cmg_steering_wraps_and_caps_base_torque() -> None:
    ctrl = CMGSteeringController(
        base_controller=_ConstantController(torque=[1.0, -1.0, 0.1]),
        max_torque_nm=[0.5, 0.5, 0.5],
        momentum_nms=[2.0, 2.0, 2.0],
        gimbal_rate_limit_rad_s=[0.1, 0.2, 0.3],
    )

    cmd = ctrl.act(_joint_belief(), t_s=0.0, budget_ms=1.0)

    assert cmd.mode_flags["mode"] == "cmg_steering"
    assert np.allclose(cmd.torque_body_nm, np.array([0.2, -0.4, 0.1]))


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_cmg_wrapper_does_not_reapply_uncapped_wheel_allocation(backend: str) -> None:
    from sim.actuators.attitude import AttitudeActuator, ReactionWheelLimits
    from sim.control.attitude.baseline import ReactionWheelPDController

    ctrl = CMGSteeringController(
        base_controller=ReactionWheelPDController(numeric_backend=backend),
        max_torque_nm=0.01,
    )
    actuator = AttitudeActuator(
        reaction_wheels=ReactionWheelLimits(
            max_torque_nm=np.ones(3), max_momentum_nms=np.ones(3), numeric_backend=backend
        )
    )
    cmd = ctrl.act(_joint_belief(omega=(0.1, 0.0, 0.0)), t_s=0.0, budget_ms=1.0)
    applied = actuator.apply(cmd, limits={}, dt_s=0.1)
    np.testing.assert_allclose(cmd.torque_body_nm, [-0.01, 0.0, 0.0])
    np.testing.assert_allclose(applied.torque_body_nm, cmd.torque_body_nm)


def test_rcs_allocation_controller_outputs_achievable_acceleration() -> None:
    ctrl = RCSAllocationAwareController(
        base_controller=_ConstantController(thrust=[1.0e-3, 0.0, 0.0]),
        mass_kg=1000.0,
        thrusters=[
            {"name": "x", "position_body_m": [0.0, 0.0, 0.0], "force_direction_body": [1.0, 0.0, 0.0], "max_thrust_n": 0.5}
        ],
    )

    cmd = ctrl.act(_joint_belief(), t_s=0.0, budget_ms=1.0)

    assert cmd.mode_flags["mode"] == "rcs_allocation_aware"
    assert np.allclose(cmd.thrust_eci_km_s2, np.array([5.0e-7, 0.0, 0.0]))
    assert cmd.mode_flags["rcs_thruster_forces_n"] == [0.5]


def test_rcs_allocation_controller_allocates_eci_force_in_body_frame() -> None:
    ctrl = RCSAllocationAwareController(
        base_controller=_ConstantController(thrust=[1.0e-6, 0.0, 0.0]),
        mass_kg=1000.0,
        thrusters=[
            {
                "name": "body_y",
                "position_body_m": [0.0, 0.0, 0.0],
                "force_direction_body": [0.0, 1.0, 0.0],
                "max_thrust_n": 2.0,
            }
        ],
    )
    q_90_deg_body_from_inertial = (np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5))

    cmd = ctrl.act(_joint_belief(quat=q_90_deg_body_from_inertial), t_s=0.0, budget_ms=1.0)

    assert np.allclose(cmd.mode_flags["rcs_thruster_forces_n"], [1.0])
    assert np.allclose(cmd.thrust_eci_km_s2, np.array([1.0e-6, 0.0, 0.0]), atol=1e-12)


def test_rcs_allocator_re_solves_coupled_bounds_after_one_active_clamp() -> None:
    direction = np.sqrt(0.5)
    ctrl = RCSAllocationAwareController(
        base_controller=_ConstantController(thrust=[8.0e-6, 10.1e-6, 0.0]),
        mass_kg=1.0,
        thrusters=[
            {"force_direction_body": [1.0, 0.0, 0.0], "max_thrust_n": 0.02},
            {"force_direction_body": [direction, direction, 0.0], "max_thrust_n": 0.001},
        ],
    )

    cmd = ctrl.act(_joint_belief(), t_s=0.0, budget_ms=1.0)
    forces = np.asarray(cmd.mode_flags["rcs_thruster_forces_n"], dtype=float)
    achieved = np.array([forces[0] + direction * forces[1], direction * forces[1], 0.0])
    requested = np.array([0.008, 0.0101, 0.0])

    assert forces[0] > 0.0
    assert forces[1] == pytest.approx(0.001)
    assert np.linalg.norm(requested - achieved) < np.linalg.norm(requested - np.array([0.0, 0.001, 0.0]))


def test_rcs_allocation_does_not_treat_relative_chief_state_as_attitude() -> None:
    ctrl = RCSAllocationAwareController(
        base_controller=_ConstantController(thrust=[1.0e-6, 0.0, 0.0]),
        mass_kg=1000.0,
        thrusters=[
            {
                "name": "body_x",
                "force_direction_body": [1.0, 0.0, 0.0],
                "max_thrust_n": 2.0,
            }
        ],
    )
    relative_state = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7000.0, 0.0, 7.5, 0.0],
        dtype=float,
    )
    belief = StateBelief(state=relative_state, covariance=np.eye(12), last_update_t_s=0.0)

    cmd = ctrl.act(belief, t_s=0.0, budget_ms=1.0)

    assert np.allclose(cmd.mode_flags["rcs_thruster_forces_n"], [1.0])
    assert np.allclose(cmd.thrust_eci_km_s2, np.array([1.0e-6, 0.0, 0.0]), atol=1e-12)


def test_electric_propulsion_controller_caps_power_limited_thrust() -> None:
    ctrl = ElectricPropulsionController(
        base_controller=_ConstantController(thrust=[1.0e-3, 0.0, 0.0]),
        mass_kg=500.0,
        max_thrust_n=2.0,
        max_power_w=100.0,
        power_per_newton_w=200.0,
    )

    cmd = ctrl.act(_joint_belief(), t_s=0.0, budget_ms=1.0)

    assert cmd.mode_flags["mode"] == "electric_propulsion_guidance"
    assert np.allclose(cmd.thrust_eci_km_s2, np.array([1.0e-6, 0.0, 0.0]))


def test_gimbaled_thruster_controller_blanks_unreachable_direction() -> None:
    ctrl = GimbaledThrusterController(
        base_controller=_ConstantController(thrust=[0.0, 1.0e-3, 0.0]),
        neutral_direction_body=[-1.0, 0.0, 0.0],
        max_gimbal_angle_rad=np.deg2rad(5.0),
    )

    cmd = ctrl.act(_joint_belief(), t_s=0.0, budget_ms=1.0)

    assert cmd.mode_flags["mode"] == "gimbaled_thruster_guidance"
    assert np.allclose(cmd.thrust_eci_km_s2, np.zeros(3))
    assert cmd.mode_flags["gimbal_angle_request_rad"] > np.deg2rad(5.0)


@pytest.mark.parametrize(
    "direction, limit",
    [([0.0, 0.0, 0.0], 0.1), ([1.0, 0.0, 0.0], float("nan"))],
)
def test_gimbaled_thruster_rejects_invalid_geometry(direction, limit) -> None:
    with pytest.raises(ValueError):
        GimbaledThrusterController(
            base_controller=_ConstantController(),
            neutral_direction_body=direction,
            max_gimbal_angle_rad=limit,
        )


def test_gimbaled_thruster_does_not_treat_relative_chief_state_as_attitude() -> None:
    ctrl = GimbaledThrusterController(
        base_controller=_ConstantController(thrust=[1.0e-6, 0.0, 0.0]),
        neutral_direction_body=[-1.0, 0.0, 0.0],
        max_gimbal_angle_rad=np.deg2rad(5.0),
    )
    relative_state = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7000.0, 0.0, 7.5, 0.0],
        dtype=float,
    )
    belief = StateBelief(state=relative_state, covariance=np.eye(12), last_update_t_s=0.0)

    cmd = ctrl.act(belief, t_s=0.0, budget_ms=1.0)

    assert np.allclose(cmd.thrust_eci_km_s2, np.array([1.0e-6, 0.0, 0.0]))
    assert cmd.mode_flags["gimbal_angle_request_rad"] == 0.0
